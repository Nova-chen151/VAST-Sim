"""Lightweight shared service errors."""


class InputError(ValueError):
    """An observation is missing, stale, unsynchronized, or noncausal."""
