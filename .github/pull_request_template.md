## Summary

Describe what changed and why. Link any related issue.

## Checklist

- [ ] Added or updated tests covering the change (`pytest` passes; note if `ODII_WEIGHTS_DIR` tests were run).
- [ ] `ruff check .` passes with no new warnings or errors.
- [ ] Updated matching documentation under `docs/` or `README.md` if behavior, CLI options, or API signatures changed.
- [ ] Preserved lazy, torch-free imports (`tests/test_*_torch_free.py` passes where applicable).
- [ ] Code and dependencies are Apache-2.0 compatible (no GPL or AGPL code). Vendored permissive code under `src/odii/_vendor/` keeps its license file, `NOTICE` entry, and `release.yml` check.
- [ ] If `frontend/` changed, rebuilt and committed `src/odii/ui/static/` (`cd frontend && npm ci && npx tsc --noEmit && npm run build`).
