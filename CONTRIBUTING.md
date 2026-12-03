# Contributing to NHANESPy

Issues are welcome from anyone. Code changes are made by the maintainer; to propose one, open an issue first.

## Issues

- **Found while using NHANESPy:** something confusing, missing, or harder than it should be.
- **Bug report:** an error or a wrong result.
- **Feature request:** an NHANES task the package should support.

Short and concrete is best.

## Development

```bash
uv sync
uv run ruff check src tests examples/*.py
uv run python -m pytest tests -q
uv build
```

CI runs these on every push to `main` and every PR.

- NumPy-style docstrings on public functions.
- Tests use fixtures and never need network access.
- Never commit NHANES downloads or generated data.

## Releases

Tagged `vX.Y.Z`. For reproducible analyses, install a tag:

```bash
python -m pip install "git+https://github.com/yusuf8834/nhanespy.git@v0.1.0"
```
