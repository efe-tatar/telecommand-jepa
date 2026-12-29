# Project conventions

JEPA-based anomaly detection on ESA-ADB Mission1 telemetry (Master's research project, team of two).

## Git

- Never add Claude (or any AI assistant) as a contributor: no `Co-Authored-By` trailers,
  no "Generated with" lines, no mention of Claude in commit messages, PR titles/descriptions
  or code comments. Commits are authored by the human committer only.
- `main` is shared with a teammate: fetch before pushing and rebase onto `origin/main`
  rather than force-pushing.

## Environment

- Managed with uv: `uv sync --extra dev`, run with `uv run python ...`.
- Machine-specific roots live in `.env` (git-ignored); copy `.env.example`.
  All other paths are derived in `paths.py`. Never hard-code dataset paths.

## Data

- The raw dataset lives outside the repo and is read-only. Channels are read directly
  from their zips via `data/esa.py`; do not extract them (limited disk space).
- `data/` contains code (loaders, exploration), not data.
- Generated files go to `WORK_ROOT` (default `outputs/`, git-ignored).
- Current working subset: channels 41-46 (the ESA-ADB Mission1 evaluation subset).
- Split dates live in `data/splits.py`. Never choose thresholds, windows or normalisation on test data.

## Modelling rules

- Strictly causal: to predict a token, use only signals and telecommands from BEFORE that
  token starts. Never use commands sent inside the predicted token or later: a command sent
  after an event starts (e.g. an operator reacting) would leak the answer.
- Applies to all four models (forecaster, forecaster + TC, JEPA, JEPA + TC). JEPA may use
  masked/bidirectional prediction as a training task, but anomaly scores must come from
  forward (causal) prediction only.
- Check: shifting every telecommand one token later at test time should not change anomaly
  scores much; if it does, the model is using commands it should not see.
- Telecommands carry identity and timing only, no arguments: planned and reaction commands
  cannot be told apart, which is a stated limitation.
