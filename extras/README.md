# Files to move by hand

These two files could not be written into place automatically.

- `Makefile.txt` → rename to `Makefile` in the repo root (enables `make test`, `make check`, `make serve`).
- `ci-checks.yml` → move to `.github/workflows/checks.yml` (runs lint, tests and offline phase checks on every push).

```bash
mv extras/Makefile.txt Makefile
mkdir -p .github/workflows && mv extras/ci-checks.yml .github/workflows/checks.yml
```

Until then, `bash setup.sh` runs the same checks.
