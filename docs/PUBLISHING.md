# Publishing checklist

- Review the README, author metadata in `CITATION.cff`, and release permissions. Set your preferred public author name and choose a license only if you hold the necessary rights.
- Create an empty GitHub repository named `continental-hgat-mos`. Choose public visibility if you intend to share the repository on a résumé. Do not pre-initialize with a README, gitignore or license when using the CLI steps below.
- From the extracted root, use `git init`, `git add .`, `git commit -m "Initial research code release"`, `git branch -M main`, `git remote add origin https://github.com/YOUR_USERNAME/continental-hgat-mos.git`, `git push -u origin main`. Replace the username. Git may ask you to configure identity or authenticate.
- Inspect the rendered README, diagrams and Actions workflow. The workflow is supplied but has not run on GitHub. Add the actual public repository URL to the résumé only after publication.
- Never upload raw weather data, ARC terminal transcripts, credentials or trained checkpoints without deliberate review.
