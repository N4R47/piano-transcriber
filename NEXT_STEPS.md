# Next Steps

**Last updated:** 2026-11-28  
**Current state:** `v0.1.0` is published on GitHub (`https://github.com/ArrayIndexOOB/piano-transcriber`, branch `main` at `b212e9a54081bf0037540c4461d4482c01ad681d`, tag `refs/tags/v0.1.0`).

---

## Completed Release Milestones

- [x] Finalized WAV + FLAC + NumPy input support and container validation (`b212e9a`).
- [x] Verified full test suite (`20 passed`), `pip check`, and wheel/sdist builds.
- [x] Audited `main` and `master` Git history for private assets (`0` leaks).
- [x] Connected `origin` (`https://github.com/ArrayIndexOOB/piano-transcriber.git`) and pushed `main`.
- [x] Created `v0.1.0` tag (`refs/tags/v0.1.0` at `b212e9a54081bf0037540c4461d4482c01ad681d`) and published the `v0.1.0` GitHub Release (`https://github.com/ArrayIndexOOB/piano-transcriber/releases/tag/v0.1.0`, verified HTTP `200` and `/releases/tags/v0.1.0` API).

---

## Immediate Next Actions

1. **Review and commit this Project Knowledge Base** (`PROJECT_CONTEXT.md`, `DECISIONS.md`, `DEVELOPMENT_LOG.md`, `NEXT_STEPS.md`, `BACKLOG.md`, `CHANGELOG.md`) to `main` once approved.
2. **Investigate `audioread>=3.0.0` in `pyproject.toml`:** Evaluate whether `audioread` should remain a direct dependency in a future cleanup release.
   - *Observed evidence:* `audioread` is not imported in `src/piano_transcriber/`, `tests/`, `examples/`, or `poc/`; `pip show audioread` lists `Required-by: piano-transcriber` only, and `librosa 1.0.1` (`Requires: ... soundfile, soxr`) does not require `audioread`.
   - *Recommendation:* Verify whether `piano-transcription-inference==0.0.6` or any `librosa.load()` edge path touches `audioread` before deciding whether to remove it in a post-`v0.1.0` release.

For long-term deferred research, upstream vendoring evaluations, and training plans, see [`BACKLOG.md`](BACKLOG.md).

---

## Blockers / Operational Notes

- **Interactive Git push:** Because Git Credential Manager (`manager`) requires interactive authentication, `git push` should be run in the user's interactive terminal rather than a non-interactive background shell.
- **Workspace paths:** Canonical folder is `C:\Users\narat\Workspaces\piano-transcriber` (`C:\Users\narat\Workspaces\youtube-piano-midi` is a Windows directory junction to it).

---

## End-of-Session Handoff Rule

At the end of every development session:
1. Update `NEXT_STEPS.md` with current status, completed items, blockers, and next actions.
2. Update `PROJECT_CONTEXT.md`, `DECISIONS.md`, `DEVELOPMENT_LOG.md`, `BACKLOG.md`, or `CHANGELOG.md` if architecture, decisions, milestones, backlog, or user-facing behavior changed.
3. Keep `README.md`, `THIRD_PARTY_NOTICES.md`, and `NEXT_STEPS.md` free of private media details, secrets, or unverified claims.
