# Security Policy

## Supported versions

Only the `main` branch is supported. Fixes are applied to `main`; older
commits and released snapshots are not patched separately.

## Reporting a vulnerability

Echo is a local, single-user research tool. It is not a hosted service and
has no multi-user trust boundary of its own.

Please report vulnerabilities privately via GitHub's private vulnerability
reporting (the repository's **Security** tab → **Report a vulnerability**).
If private reporting is unavailable, open an issue describing the problem
in general terms — without exploit details, proof-of-concept code, or
secrets — and a maintainer will follow up to move details to a private
channel.

## Trust boundaries

- **Checkpoints are trusted input.** Loading a checkpoint executes the
  model-definition code paths needed to reconstruct it; only load
  checkpoints from sources you trust. Resume and generation reject
  incompatible or legacy-normalization checkpoints rather than silently
  reinterpreting them, but that is a compatibility check, not a sandbox.
- **Training recipes are trusted input.** JSON recipes passed to the
  unattended job controller (`echo_jobs.py`) are executed as local
  commands with your user privileges. Only run recipes you have reviewed.
- **Corpora and tokenizers** are read as data, but malformed inputs can
  still trigger crashes or excessive resource use. Treat untrusted data
  accordingly and run experiments in an environment you control.

There is no guarantee of a response timeline; this is a research project
maintained on a best-effort basis.
