# lightspeed

Fast, zoomable plots of very large series, from min/max level-of-detail
pyramids cached in HDF5.

This repository holds three Python packages, one uv workspace
(`pyproject.toml` here):

| Directory | Package |
|---|---|
| [`python/`](python/) | `lightspeed-series` on PyPI (`import lightspeed`): the plots and their pyramid cache |
| [`seriessource/`](seriessource/) | `seriessource`: the specs of recordings lightspeed plots ([doc/seriessource.md](doc/seriessource.md)) |
| [`pfig/`](pfig/) | `pfig`: the `.pfig` figure-package format, one figure and the recordings it draws ([pfig/doc/pfig-format.md](pfig/doc/pfig-format.md)); it needs only seriessource |

The pyramid cache's file format is written down in
[doc/cache-format.md](doc/cache-format.md); a change to it bumps its
`schema_version`.

## Planned

- **Rolling series**: live data arriving while the series is plotted, with the
  pyramid extended as samples come in rather than rebuilt. Proposed design:
  [doc/rolling-series.md](doc/rolling-series.md).

## Python

lightspeed and pfig are developed against the seriessource beside them:

```sh
cd python
uv sync
uv run pytest
uv build --out-dir dist   # sdist and wheel into python/dist/
```

## Releases

lightspeed is released from its git tags. Its version is `version` in
`python/pyproject.toml`; push the tag `python-v<version>` and
`.github/workflows/publish.yml` runs the tests, builds, checks the built
version matches the tag, and uploads to PyPI through Trusted Publishing (no
token):

```sh
git tag -a python-v0.1.0 -m "lightspeed (Python) 0.1.0"
git push origin python-v0.1.0
```

## Licence

MIT - see [LICENSE](LICENSE).
