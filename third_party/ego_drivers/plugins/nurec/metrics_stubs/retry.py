"""Small offline replacement for the optional ``retry`` package.

The local NAVSIM scorer never calls NuPlan's S3 helpers.  This decorator keeps
their module importable while preserving the wrapped function's behaviour if
it is accidentally used.
"""

from functools import wraps


def retry(*_args, **_kwargs):
    def decorate(function):
        @wraps(function)
        def wrapped(*args, **kwargs):
            return function(*args, **kwargs)

        return wrapped

    return decorate
