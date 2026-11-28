"""Provenance checks for causal VAST caches and their training statistics."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any
import warnings

import torch


# Version 2 preserves observed validity and fixes boxes at the current frame.
VAST_CACHE_VERSION = 2


def _validate_version(version: Any, *, required: bool, source: str, warn: bool) -> bool:
    try:
        versions = torch.as_tensor(version)
        valid = bool(versions.numel() and (versions == VAST_CACHE_VERSION).all())
    except (TypeError, ValueError, RuntimeError):
        valid = False
    if valid:
        return True
    message = (
        f"{source} lacks causal VAST cache version {VAST_CACHE_VERSION} provenance. "
        "Rebuild caches with `python -m vast.data_preprocess` and use the matching "
        "version-2 training statistics supplied with your checkpoint."
    )
    if required:
        raise RuntimeError(message)
    if warn:
        warnings.warn(
            message + " Legacy compatibility is enabled; these inputs may contain future information.",
            RuntimeWarning,
            stacklevel=3,
        )
    return False


def validate_causal_cache(
    data: Any, *, required: bool, source: str = "VAST cache", warn: bool = True
) -> bool:
    """Validate scalar cache metadata or the versions collated by PyG."""

    version = (
        data.get("afm_cache_version")
        if isinstance(data, Mapping)
        else getattr(data, "afm_cache_version", None)
    )
    return _validate_version(version, required=required, source=source, warn=warn)


def validate_causal_stats(
    stats: Mapping[str, Any], *, required: bool, source: str = "VAST statistics", warn: bool = True
) -> bool:
    """Require statistics to have been estimated from version 2 caches."""

    return _validate_version(
        stats.get("afm_cache_version"), required=required, source=source, warn=warn
    )
