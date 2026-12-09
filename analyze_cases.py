"""No-training diagnostics and held-out empirical prediction intervals.
Intervals are marginal lead-specific validation residual quantiles, not formal
exchangeability-based conformal guarantees for correlated meteorological data.
"""
import argparse,json,csv
from pathlib import Path
import numpy as np
from datetime import datetime

def main():
 p=argparse.ArgumentParser(description=__doc__);p.add_argument('--run',required=True);p.add_argument('--output',required=True);p.add_argument('--allow-test',action='store_true');a=p.parse_args();r=Path(a.run);out=Path(a.output);out.mkdir(parents=True,exist_ok=True)
 with np.load(r/'validation_cases.npz',allow_pickle=False) as v:
  val=v['cases'];leads=v['leads'];ids=v['target_indices'];cal={}
  for j,h in enumerate(leads):
   e=val[:,j,:,1]-val[:,j,:,2];e=e[np.isfinite(e)]
   if len(e)>=100:cal[str(int(h))]={'lower_c':float(np.quantile(e,.05)),'upper_c':float(np.quantile(e,.95)),'n':len(e)}
 (out/'calibration.json').write_text(json.dumps({'method':'validation marginal residual quantiles, 5th and 95th; no formal coverage guarantee','by_lead':cal},indent=2))
 if not a.allow_test:return
 with np.load(r/'test_cases.npz',allow_pickle=False) as v:
  assert np.array_equal(v['leads'],leads) and np.array_equal(v['target_indices'],ids);c=v['cases'];dates=[datetime.fromisoformat(str(x)) for x in v['init_utc']]
 months=np.array([x.month for x in dates]);rows=[]
 for j,h in enumerate(leads):
  raw,obs,pred,local=np.moveaxis(c[:,j],-1,0);valid=np.isfinite(raw)&np.isfinite(obs)&np.isfinite(pred);delta=raw-local
  groups={'all':np.ones(raw.shape,bool),'DJF':np.isin(months,[12,1,2])[:,None],'MAM':np.isin(months,[3,4,5])[:,None],'JJA':np.isin(months,[6,7,8])[:,None],'SON':np.isin(months,[9,10,11])[:,None],'HRRR_cooling_ge_8C':delta<=-8,'HRRR_warming_ge_8C':delta>=8,'HRRR_change_lt_3C':abs(delta)<3,'observed_below_freezing':obs<0,'observed_above_30C':obs>=30}
  for label,mask in groups.items():
   m=valid&mask;n=int(m.sum());e=(pred-obs)[m];b=(raw-obs)[m];interval=cal.get(str(int(h)));coverage=float(np.mean((-e>=interval['lower_c'])&(-e<=interval['upper_c']))) if n and interval else None
   rows.append(dict(lead=int(h),group=label,n=n,rmse=float(np.sqrt(np.mean(e**2))) if n else None,raw_rmse=float(np.sqrt(np.mean(b**2))) if n else None,mae=float(np.mean(abs(e))) if n else None,bias=float(np.mean(e)) if n else None,fraction_improved=float(np.mean(abs(e)<abs(b))) if n else None,interval_coverage=coverage))
 with (out/'regime_metrics.csv').open('w',newline='') as f:
  w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
if __name__=='__main__':main()
