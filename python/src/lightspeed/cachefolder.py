from __future__ import annotations

import os
from pathlib import Path

import seriessource as ss

CACHE_FOLDER_ENV_VAR = "LIGHTSPEED_CACHE_FOLDER"


def resolve_cache_folder(cache_folder: str | Path | None = None) -> Path:
    """The folder pyramids are cached in, made if it is not there.

    In order: `cache_folder` if given (an application that keeps its own cache
    passes it), then `$LIGHTSPEED_CACHE_FOLDER`, then
    `ss.user_cache_folder()/lightspeed`, the user's cache folder that
    seriessource's downloads are in too.
    """
    if cache_folder is not None:
        path = Path(cache_folder)
    elif os.environ.get(CACHE_FOLDER_ENV_VAR):
        path = Path(os.environ[CACHE_FOLDER_ENV_VAR])
    else:
        path = ss.user_cache_folder() / "lightspeed"
    path = path.expanduser().resolve()
    path.mkdir(parents=True, exist_ok=True)
    return path
