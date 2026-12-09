"""Continental HRRR MOS: heterogeneous, edge-aware bipartite attention.

All coordinates are degrees (latitude, longitude); elevations are metres;
winds are eastward/northward m/s; lead times are hours. No future data are
read by this module. The caller must enforce the as-of data contract.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Mapping
import math

import torch
from torch import Tensor, nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint

SOURCE_TYPES = ("station", "gfs", "goes")


@dataclass(frozen=True)
class ModelConfig:
    station_dim: int
    gfs_dim: int
    target_dim: int
    bands: int = 3
    patch_size: int = 32
    embedding: int = 64
    heads: int = 4
    dropout: float = 0.1
    query_chunk: int = 16
    patch_chunk: int = 256
    checkpoint_chunks: bool = True
    min_patch_valid: float = 0.5
    max_radius_km: float | None = None
    modalities: tuple[str,...] = SOURCE_TYPES
    uniform_attention: bool = False
    transport_mode: str = "constant"  # distance, constant, rk4, 3d, dispersion
    transport_prior_strength: float = 0.0  # optional soft log-prior, default off
    transport_prior_width_km: float = 500.0

    # v5.2 identity fields; old data manifests need not contain them.
    attention_architecture: str = "multiscale_v52"
    scale_radii_km: tuple[tuple[float, float], ...] = ((50., 500.), (150., 750.), (150., 750.))

    temporal_architecture: str = "node_history_v53"
    history_hours: tuple[int,...] = (6, 12, 24)

    def __post_init__(self):
        if self.temporal_architecture != "node_history_v53" or tuple(self.history_hours) != (6,12,24):
            raise ValueError("Unexpected temporal configuration")
        if self.attention_architecture != "multiscale_v52":
            raise ValueError("Incorrect architecture identity")
        if len(self.scale_radii_km) != len(SOURCE_TYPES) or any(
            len(r) != 2 or not all(math.isfinite(x) for x in r) or not 0 < r[0] < r[1]
            for r in self.scale_radii_km
        ):
            raise ValueError("Each modality needs two increasing positive radii")
        if self.transport_mode not in ("distance", "constant", "rk4", "3d", "dispersion") or not math.isfinite(self.transport_prior_strength) or self.transport_prior_strength < 0 or not math.isfinite(self.transport_prior_width_km) or self.transport_prior_width_km <= 0:
            raise ValueError("Invalid transport configuration")
        if self.transport_prior_strength and self.transport_mode not in ("rk4", "3d", "dispersion"):
            raise ValueError("Transport prior requires RK4 origins")
        if not self.modalities or any(s not in SOURCE_TYPES for s in self.modalities):
            raise ValueError("Invalid modalities")
        if min(self.station_dim, self.gfs_dim, self.target_dim, self.bands,
               self.embedding, self.heads, self.query_chunk, self.patch_chunk) <= 0:
            raise ValueError("Dimensions and chunk sizes must be positive")
        if self.embedding % self.heads or self.patch_size < 4:
            raise ValueError("embedding must be divisible by heads; patch_size >= 4")
        if not 0 <= self.dropout < 1 or not 0 < self.min_patch_valid <= 1:
            raise ValueError("Invalid dropout or patch validity threshold")
        if self.max_radius_km is not None and self.max_radius_km <= 0:
            raise ValueError("max_radius_km must be positive or None")


def mlp(d_in: int, d_out: int) -> nn.Sequential:
    return nn.Sequential(nn.Linear(d_in, 128), nn.GELU(), nn.Linear(128, d_out),
                         nn.LayerNorm(d_out))


def geo_embedding(geo: Tensor) -> Tensor:
    """Five features: spherical position, scaled elevation, elevation mask."""
    lat, lon = torch.deg2rad(geo[..., 0]), torch.deg2rad(geo[..., 1])
    elev = geo[..., 2]
    return torch.stack((lat.cos()*lon.cos(), lat.cos()*lon.sin(), lat.sin(),
                        torch.nan_to_num(elev, nan=0., posinf=0., neginf=0.)/3000.,
                        torch.isfinite(elev).float()), dim=-1)


def clean_features(x: Tensor) -> tuple[Tensor, Tensor]:
    valid = torch.isfinite(x)
    return torch.where(valid, x, 0.), valid


class TabularEncoder(nn.Module):
    def __init__(self, d_in: int, d_out: int):
        super().__init__()
        self.net = mlp(2*d_in+5, d_out)

    def forward(self, x: Tensor, geo: Tensor) -> Tensor:
        x, valid = clean_features(x)
        g = geo_embedding(geo).unsqueeze(0).expand(x.shape[0], -1, -1)
        return self.net(torch.cat((x, valid.to(x.dtype), g), dim=-1))


class SatelliteEncoder(nn.Module):
    """One shared CNN for every geographically anchored GOES patch."""
    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.cfg = cfg
        # Per-band validity channels distinguish missing pixels from real zeros.
        self.cnn = nn.Sequential(
            nn.Conv2d(2*cfg.bands, 16, 3, padding=1), nn.GELU(), nn.MaxPool2d(2),
            nn.Conv2d(16, 32, 3, padding=1), nn.GELU(), nn.MaxPool2d(2),
            nn.Conv2d(32, 64, 3, padding=1), nn.GELU(),
            nn.AdaptiveAvgPool2d(1), nn.Flatten(1),
        )
        self.project = nn.Sequential(nn.Linear(64+5, cfg.embedding),
                                     nn.LayerNorm(cfg.embedding))

    def forward(self, image: Tensor, geo: Tensor,
                pixel_mask: Tensor | None = None) -> tuple[Tensor, Tensor]:
        """image [B,C,H,W], geo [ceil(H/P)*ceil(W/P),3], row-major."""
        b, c, h, w = image.shape
        p = self.cfg.patch_size
        if c != self.cfg.bands:
            raise ValueError(f"Expected {self.cfg.bands} satellite bands, got {c}")
        valid = torch.isfinite(image)
        if pixel_mask is not None:
            valid = valid & pixel_mask.bool()  # [B,1,H,W] or [B,C,H,W]
        image = torch.where(valid, image, 0.)
        pad = (0, (-w) % p, 0, (-h) % p)
        image = F.pad(image, pad)
        valid = F.pad(valid, pad, value=False)
        # Patch order: row then column. Padded pixels are always invalid.
        def tile(a: Tensor) -> Tensor:
            return a.unfold(2,p,p).unfold(3,p,p).permute(0,2,3,1,4,5).reshape(-1,c,p,p)
        patches, masks = tile(image), tile(valid)
        n = patches.shape[0]//b
        if geo.shape != (n,3):
            raise ValueError(f"GOES patch geo must have shape ({n},3)")
        patch_valid = masks.float().mean(dim=(1,2,3)) >= self.cfg.min_patch_valid
        enc = []
        for start in range(0, patches.shape[0], self.cfg.patch_chunk):
            sl = slice(start, start+self.cfg.patch_chunk)
            inp = torch.cat((patches[sl], masks[sl].to(patches.dtype)), dim=1)
            if self.training and self.cfg.checkpoint_chunks and torch.is_grad_enabled():
                enc.append(checkpoint(self.cnn, inp, use_reentrant=False))
            else:
                enc.append(self.cnn(inp))
        z = torch.cat(enc).reshape(b,n,64)
        g = geo_embedding(geo).unsqueeze(0).expand(b,-1,-1)
        return self.project(torch.cat((z,g), dim=-1)), patch_valid.reshape(b,n)


def edge_features(target_geo: Tensor, source_geo: Tensor, lead: Tensor,
                  wind: Tensor) -> tuple[Tensor, Tensor]:
    """[Q,3], [N,3], [Q], [B,N,2] -> [B,Q,N,10], distance [Q,N].

    Great-circle distance and initial bearing from source toward target.
    Transport features are heuristic, not a hard dynamical constraint.
    """
    tlat, tlon = torch.deg2rad(target_geo[:,0,None]), torch.deg2rad(target_geo[:,1,None])
    slat, slon = torch.deg2rad(source_geo[None,:,0]), torch.deg2rad(source_geo[None,:,1])
    dl = tlon-slon
    a = ((tlat-slat).mul(.5).sin().square() + slat.cos()*tlat.cos()*dl.mul(.5).sin().square()).clamp(0,1)
    dist = 6371.0088*2*torch.asin(a.sqrt())
    east = dl.sin()*tlat.cos()
    north = slat.cos()*tlat.sin()-slat.sin()*tlat.cos()*dl.cos()
    norm = (east.square()+north.square()).sqrt().clamp_min(1e-8)
    east, north = east/norm, north/norm
    elev = target_geo[:,2,None]-source_geo[None,:,2]
    elev_valid = torch.isfinite(elev)
    elev = torch.where(elev_valid,elev,0.)/3000.
    wind_valid = torch.isfinite(wind).all(dim=-1)
    wind = torch.where(wind_valid[...,None], wind, 0.)
    u, v = wind[:,None,:,0], wind[:,None,:,1]
    along = u*east+v*north
    cross = -u*north+v*east
    # Displacement residual in a local source-to-target bearing frame.
    travel = lead[None,:,None]*3.6  # m/s * hours -> km
    resid = ((dist-along*travel).square()+(cross*travel).square()).sqrt()
    resid = torch.where(wind_valid[:,None,:],resid,0.)
    b = wind.shape[0]
    def expand(x): return x.unsqueeze(0).expand(b,-1,-1)
    return torch.stack((expand(dist/1000.), expand(east), expand(north),
                        expand(elev), expand(elev_valid.float()),
                        along/20.,cross/20.,resid/1000.,
                        wind_valid[:,None,:].expand(-1,lead.numel(),-1).float(),
                        expand((lead[:,None]/48.).expand_as(dist))), dim=-1), dist


def trajectory_features(origins: Tensor, source_geo: Tensor) -> tuple[Tensor, Tensor, Tensor]:
    """Origins [B,Q,3,2], sources [N,3] -> [B,Q,N,6] and distance/mask.
    Distance channels in 1000 km units, validity channels separate. All
    source modalities use the same upstream locations, regardless of winds.
    """
    valid=torch.isfinite(origins).all(-1)
    safe=torch.where(valid[...,None],origins,0.).float()
    la,lo=torch.deg2rad(safe[...,0,None]),torch.deg2rad(safe[...,1,None])
    sa,so=torch.deg2rad(source_geo[:,0]),torch.deg2rad(source_geo[:,1])
    a=((la-sa).mul(.5).sin().square()+la.cos()*sa.cos()*(lo-so).mul(.5).sin().square()).clamp(0,1)
    dist=(6371.0088*2*torch.asin(a.sqrt())).transpose(-1,-2)
    mask=valid[:,:,None,:].expand_as(dist)
    dist=torch.where(mask,dist,0.)
    return torch.cat([dist/1000.,mask.float()],-1),dist,mask


class EdgeCrossAttention(nn.Module):
    """Independent Q/K/V and edge bias for one source type; four heads by default."""
    def __init__(self, cfg: ModelConfig, source_type: str):
        super().__init__()
        self.cfg = cfg
        self.radii = cfg.scale_radii_km[SOURCE_TYPES.index(source_type)]
        d, h = cfg.embedding, cfg.heads
        self.q, self.k, self.v = (nn.Linear(d,d,bias=False) for _ in range(3))
        # Edge bias is factorized from Q/K to avoid enormous pairwise embeddings.
        self.edge = nn.Sequential(nn.Linear(19,16), nn.GELU(), nn.Linear(16,h))
        # Gate uses the projected target query (state and lead) and log counts
        # of valid sources per geographical band. One scale distribution per head.
        self.scale_gate = nn.Linear(d+3, h*3)
        nn.init.zeros_(self.scale_gate.weight)
        nn.init.zeros_(self.scale_gate.bias)

    def _chunk(self, q, k, v, tg, sg, lead, wind, mask, origins, spread, *, return_weights=False):
        # A geographical baseline excludes wind alignment AND constant residual.
        if self.cfg.transport_mode == 'distance': wind = torch.full_like(wind,float('nan'))
        edge, dist = edge_features(tg,sg,lead,wind)
        if self.cfg.transport_mode in ('rk4','3d','dispersion'):
            extra,td,tm=trajectory_features(origins,sg)
        else:
            extra=edge.new_zeros((*edge.shape[:-1],6))
        if self.cfg.transport_mode == 'dispersion':
            sv=torch.isfinite(spread)&(spread>=0)
            # Width floor accounts for unresolved motion and low-member sampling.
            width=torch.where(sv,spread,0.).clamp_min(50.)[:,:,None,:]
            prox=torch.exp(-.5*(td/width).square())*(sv[:,:,None,:]&tm)
        else:
            prox=edge.new_zeros((*edge.shape[:-1],3))
        bias = self.edge(torch.cat([edge,extra,prox],dim=-1)).permute(0,3,1,2).float()
        if self.cfg.transport_prior_strength:
            # Mean of Gaussian proximity scores over valid pressure levels.
            # Clip the log prior to keep this a soft, not a hard constraint.
            prior=(torch.exp(-.5*(td/self.cfg.transport_prior_width_km).square())*tm).sum(-1)/tm.sum(-1).clamp_min(1)
            lp=torch.where(tm.any(-1),prior.clamp_min(1e-6).log(),0.)
            bias=bias+self.cfg.transport_prior_strength*lp[:,None]
        scores = torch.matmul(q.float(),k.float().transpose(-1,-2))/math.sqrt(q.shape[-1]) + bias
        allowed = mask[:,None,None,:]
        if self.cfg.max_radius_km is not None:
            allowed = allowed & (dist[None,None,:,:] <= self.cfg.max_radius_km)
        if self.cfg.uniform_attention: scores = torch.zeros_like(scores)
        weights, _ = self.scale_weights(scores, q, allowed, dist)
        out = torch.matmul(weights.to(v.dtype),v).transpose(1,2).flatten(2)
        return (out,weights) if return_weights else out

    def scale_weights(self, scores, q, allowed, dist):
        """Return effective [B,H,Q,N] weights and [B,H,Q,3] scale gates.

        Bands are disjoint geographical annuli; transport remains in scores.
        Empty annuli and fully absent modalities have exactly zero mass.
        Sharing V across scales permits one value matmul instead of three.
        """
        near, far = self.radii
        bands = (dist <= near, (dist > near) & (dist <= far), dist > far)
        masks = [allowed & band[None,None] for band in bands]
        counts = torch.stack([m.sum(-1) for m in masks], -1)  # B,1,Q,3
        present = counts > 0
        b,h,nq,dh = q.shape
        gate_input = torch.cat((q.transpose(1,2).reshape(b,nq,h*dh),
                                counts[:,0].float().log1p().to(q.dtype)), -1)
        logits = self.scale_gate(gate_input).reshape(b,nq,h,3).transpose(1,2).float()
        logits = logits.masked_fill(~present,-torch.inf)
        logits = torch.where(present.any(-1,keepdim=True),logits,0.)
        gates = torch.softmax(logits,-1).masked_fill(~present,0.)
        weights = torch.zeros_like(scores)
        for i,mask in enumerate(masks):
            masked = scores.masked_fill(~mask,-torch.inf)
            safe = torch.where(present[...,i,None],masked,0.)
            within = torch.softmax(safe,-1).masked_fill(~mask,0.)
            weights = weights + gates[...,i,None]*within
        return weights,gates

    def forward(self, query, source, target_geo, source_geo, lead, wind, mask,
                return_weights=False, origins=None, spread=None):
        b, qn, d = query.shape
        if origins is None:
            if self.cfg.transport_mode in ("rk4","3d","dispersion"): raise ValueError("RK4 mode requires transport_origins")
            origins=query.new_zeros((b,qn,3,2))
        if spread is None:
            if self.cfg.transport_mode == "dispersion": raise ValueError("dispersion requires transport_spread")
            spread=query.new_full((b,qn,3),float("nan"))
        n, h = source.shape[1], self.cfg.heads
        def heads(x): return x.reshape(b,-1,h,d//h).transpose(1,2)
        q,k,v = heads(self.q(query)),heads(self.k(source)),heads(self.v(source))
        outputs, weights = [], []
        for start in range(0,qn,self.cfg.query_chunk):
            sl = slice(start,start+self.cfg.query_chunk)
            args = (q[:,:,sl], k,v,target_geo[sl],source_geo,lead[sl],wind,mask,origins[:,sl],spread[:,sl])
            if return_weights:
                out,w = self._chunk(*args,return_weights=True)
                outputs.append(out); weights.append(w)
            elif self.training and self.cfg.checkpoint_chunks and torch.is_grad_enabled():
                outputs.append(checkpoint(self._chunk,*args,use_reentrant=False))
            else:
                outputs.append(self._chunk(*args))
        return torch.cat(outputs,dim=1), torch.cat(weights,dim=2) if return_weights else None


class TemporalNodeAttention(nn.Module):
    """Current node queries its own past; no cross-node or future access.

    current [B,N,D], past [B,K,N,D], valid [B,K,N].
    Missing history produces exactly the original current embedding.
    """
    def __init__(self, cfg):
        super().__init__()
        d,h=cfg.embedding,cfg.heads
        self.heads=h; self.width=d//h
        self.lag=nn.Parameter(torch.zeros(len(cfg.history_hours),d))
        self.q=nn.Linear(d,d,bias=False)
        self.k=nn.Linear(d,d,bias=False)
        self.v=nn.Linear(d,d,bias=False)
        self.out=nn.Linear(d,d,bias=False)
        self.gate=nn.Linear(2*d,d)
        nn.init.zeros_(self.gate.weight); nn.init.constant_(self.gate.bias,-2.)

    def forward(self,current,past,valid,return_attention=False):
        b,n,d=current.shape; k=past.shape[1]; h=self.heads; w=self.width
        if past.shape!=(b,k,n,d) or valid.shape!=(b,k,n) or k!=len(self.lag):
            raise ValueError('Invalid history shape')
        # Time embeddings affect both key and message; missing slots cannot contribute.
        past=past+self.lag[None,:,None,:].to(past.dtype)
        q=self.q(current).reshape(b,n,h,w)
        keys=self.k(past).reshape(b,k,n,h,w)
        values=self.v(past).reshape(b,k,n,h,w)
        scores=(q[:,None]*keys).sum(-1).float()/math.sqrt(w)
        m=valid[...,None].bool()
        # Avoid all-masked softmax NaNs; zero the invalid entries after normalization.
        weights=torch.softmax(scores.masked_fill(~m,-1e9),dim=1)*m
        ctx=(weights[...,None].to(values.dtype)*values).sum(1).reshape(b,n,d)
        ctx=self.out(ctx)
        update=torch.sigmoid(self.gate(torch.cat([current,ctx],-1)))*ctx
        result=current+update*valid.any(1)[...,None].to(update.dtype)
        return (result,weights) if return_attention else result


class ContinentalMOS(nn.Module):
    """Shared target-conditioned CNN–GAT–MLP. No source-to-source layers initially.

    batch: station [B,Ns,Ds], gfs [B,Ng,Dg], goes [B,C,H,W],
      target [B,L,M,Dq], hrrr [B,L,M], optional source masks [B,N],
      optional station_wind/gfs_wind/goes_wind [B,N,2], goes_pixel_mask;
      transport_origins [B,L,M,3,2] required for rk4, levels 850/700/500 hPa.
    geometry: station/gfs/goes/target each [N,3] (static latitude,lon,elevation).
    leads: [L] common forecast horizons in hours. Output [B,L,M].
    """
    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.cfg = cfg
        d = cfg.embedding
        self.station_encoder = TabularEncoder(cfg.station_dim,d)
        self.gfs_encoder = TabularEncoder(cfg.gfs_dim,d)
        self.goes_encoder = SatelliteEncoder(cfg)
        self.target_encoder = mlp(2*cfg.target_dim+5+2,d)
        self.attention = nn.ModuleDict({s:EdgeCrossAttention(cfg,s) for s in SOURCE_TYPES})
        # Per-type normalization, followed by learned cross-modality fusion.
        self.fusion = nn.Sequential(nn.Linear(3*d,d,bias=False),nn.GELU())
        # Cheap target-conditioned reliability gating. Neutral initialization,
        # independent gates (not attention probabilities), exactly zero absent modality.
        self.reliability = nn.Linear(d+3,3)
        nn.init.zeros_(self.reliability.weight);nn.init.zeros_(self.reliability.bias)
        self.regression = nn.Sequential(nn.Linear(2*d,128),nn.GELU(),nn.Dropout(cfg.dropout),
                                        nn.Linear(128,64),nn.GELU(),nn.Dropout(cfg.dropout),
                                        nn.Linear(64,32),nn.GELU(),nn.Linear(32,1))
        # Added after v5.2 modules to preserve their seeded initialization.
        self.temporal=nn.ModuleDict({r:TemporalNodeAttention(cfg) for r in ("station","gfs") if r in cfg.modalities})

    def forward(self, batch: Mapping[str,Tensor], geometry: Mapping[str,Tensor],
                leads: Tensor, *, return_attention: bool=False):
        target = batch['target']
        b,l,m,dq = target.shape
        if leads.shape != (l,) or geometry['target'].shape != (m,3):
            raise ValueError('Target dimensions and lead array disagree')
        if dq != self.cfg.target_dim or batch['hrrr'].shape != (b,l,m):
            raise ValueError('Invalid target feature or HRRR shape')
        # A lead-major ordering makes reshaping back to [B,L,M] unambiguous.
        lead = leads.float().repeat_interleave(m)
        tg = geometry['target'].repeat(l,1).float()
        origins=batch.get('transport_3d_origins' if self.cfg.transport_mode in ('3d','dispersion') else 'transport_origins')
        spread=batch.get('transport_spread')
        if self.cfg.transport_mode in ('rk4','3d','dispersion'):
            if origins is None or origins.shape != (b,l,m,3,2): raise ValueError('Expected transport_origins [B,L,M,3,2] for RK4')
            origins=origins.flatten(1,2).float()
        else: origins=None
        if self.cfg.transport_mode == 'dispersion':
            if spread is None or spread.shape != (b,l,m,3): raise ValueError('Expected transport_spread [B,L,M,3]')
            spread=spread.flatten(1,2).float()
        else: spread=None
        target, valid = clean_features(target.flatten(1,2))
        hr = batch['hrrr'].flatten(1,2)
        # Raw HRRR in Celsius; scale separately from standardized input features.
        hr_scaled = torch.where(torch.isfinite(hr),hr/30.,0.)
        q = self.target_encoder(torch.cat((target,valid.to(target.dtype),
            geo_embedding(tg)[None].expand(b,-1,-1),
            (lead[None,:,None]/48.).expand(b,-1,-1),hr_scaled[...,None]),dim=-1))
        z, masks, temporal_diagnostics = {}, {}, {}
        for s,enc in [('station',self.station_encoder),('gfs',self.gfs_encoder)]:
            if s in self.cfg.modalities:
                z[s]=enc(batch[s],geometry[s]); masks[s]=torch.isfinite(batch[s]).any(dim=-1)
                hist=batch[s+'_history']; valid_history=batch[s+'_history_mask'].bool()
                if hist.shape!=(b,len(self.cfg.history_hours),len(geometry[s]),batch[s].shape[-1]):
                    raise ValueError(f'Invalid {s} history dimensions')
                valid_history=valid_history & torch.isfinite(hist).any(-1)
                past=enc(hist.flatten(0,1),geometry[s]).reshape(b,len(self.cfg.history_hours),len(geometry[s]),-1)
                if return_attention:
                    z[s],temporal_diagnostics[s]=self.temporal[s](z[s],past,valid_history,True)
                else:
                    z[s]=self.temporal[s](z[s],past,valid_history)
        if 'goes' in self.cfg.modalities:
            z['goes'],masks['goes']=self.goes_encoder(batch['goes'],geometry['goes'],batch.get('goes_pixel_mask'))
        context, diagnostics, fractions = [], {}, []
        for s in SOURCE_TYPES:
            if s not in self.cfg.modalities:
                context.append(torch.zeros_like(q)); fractions.append(q.new_zeros(b)); continue
            n = z[s].shape[1]
            if geometry[s].shape != (n,3):
                raise ValueError(f'Invalid {s} geometry shape')
            mask = masks[s]
            if s+'_mask' in batch: mask = mask & batch[s+'_mask'].bool()
            fractions.append(mask.float().mean(-1))
            wind = batch.get(s+'_wind')
            if wind is None:
                wind = torch.full((b,n,2),float('nan'),device=q.device,dtype=torch.float32)
            out, weights = self.attention[s](q,z[s],tg,geometry[s].float(),lead,wind.float(),mask,return_attention,origins,spread)
            context.append(out)
            if return_attention:
                diagnostics[s] = weights.reshape(b,self.cfg.heads,l,m,n)
        coverage=torch.stack(fractions,-1).to(q.dtype)
        gates=2*torch.sigmoid(self.reliability(torch.cat([q,coverage[:,None,:].expand(-1,q.shape[1],-1)],-1)))
        gates=gates*(coverage[:,None,:]>0)
        context = self.fusion(torch.cat([c*gates[...,i,None] for i,c in enumerate(context)],dim=-1))
        error = self.regression(torch.cat((q,context),dim=-1)).squeeze(-1).reshape(b,l,m)
        result = {'error':error,'corrected':batch['hrrr']+error}
        if return_attention:
            result['attention'] = diagnostics
            result['temporal_attention'] = temporal_diagnostics
            result['modality_gate'] = gates.reshape(b,l,m,3)
        return result


def loss_terms(pred: Tensor, hrrr: Tensor, observed: Tensor,
               mask: Tensor | None = None) -> tuple[Tensor,Tensor]:
    """SSE and number of valid labels; safe for NaN/missing labels."""
    valid = torch.isfinite(hrrr) & torch.isfinite(observed)
    if mask is not None: valid = valid & mask.bool()
    error = torch.where(valid,observed,0.)-torch.where(valid,hrrr,0.)
    residual = torch.where(valid,pred-error,0.)
    return residual.float().square().sum(),valid.sum()
