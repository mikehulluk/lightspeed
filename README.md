# lightspeed

Fast, zoomable plots of very large series, from min/max level-of-detail
pyramids cached in HDF5.

This repository holds three Python packages, one uv workspace
(`pyproject.toml` here):

| Directory | Package |
|---|---|
| [`python/`](python/) | `lightspeed-series` on PyPI (`import lightspeed`): the plots and their pyramid cache |
| [`seriessource/`](seriessource/) | `seriessource`: the specs of recordings lightspeed plots ([doc/seriessource.md](doc/seriessource.md)) |
| [`figo/`](figo/) | `figo` (on PyPI as `figo-format`): the `.figo` figure-package format, one figure and the recordings it draws ([figo/doc/figo-format.md](figo/doc/figo-format.md)); it needs only seriessource |

The pyramid cache's file format is written down in
[doc/cache-format.md](doc/cache-format.md); a change to it bumps its
`schema_version`.

## Planned

- **Rolling series**: live data arriving while the series is plotted, with the
  pyramid extended as samples come in rather than rebuilt. Proposed design:
  [doc/rolling-series.md](doc/rolling-series.md).

## Python

lightspeed and figo are developed against the seriessource beside them:

```sh
cd python
uv sync
uv run pytest
uv build --out-dir dist   # sdist and wheel into python/dist/
```

## Releases

Each package is released on its own, from its own git tag. Its version is
`version` in its `pyproject.toml`; push the tag that names the package and
that version, and `.github/workflows/publish.yml` runs its tests, builds it
as PyPI will see it (`uv build --no-sources`), checks the built version
matches the tag, and uploads to PyPI through Trusted Publishing (no token).
Each package publishes from a GitHub environment of its own, which its
publisher on PyPI names:

| Tag | Package | Environment |
| --- | --- | --- |
| `seriessource-v<version>` | `seriessource/` (seriessource) | `pypi-seriessource` |
| `figo-v<version>` | `figo/` (figo-format, imported as `figo`) | `pypi-figo-format` |
| `python-v<version>` | `python/` (lightspeed-series) | `pypi` |

Release seriessource before the packages that need a new version of it:

```sh
git tag -a seriessource-v0.0.1 -m "seriessource 0.0.1"
git push origin seriessource-v0.0.1
```

## Licence

MIT - see [LICENSE](LICENSE).
