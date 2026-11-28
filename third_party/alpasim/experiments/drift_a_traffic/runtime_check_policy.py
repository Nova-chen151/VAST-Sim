"""Shared normal-first policy for formal traffic generation and publication.

Formal launch defaults to normal_first; standalone library calls retain enforce.
Each replan starts normal, then a typed certification rejection may activate the
existing relaxed path within that request. Relaxed output is not certified road,
height, clearance or recovery feasibility. Actual history, numeric validity and
official ego collision/evaluation always remain active.
"""
import os
from contextlib import contextmanager
from contextvars import ContextVar
from functools import wraps

VERSION = 'normal_first_relaxed_continuation_v2_20261027'
ENV = 'NUREC_EXTRA_RUNTIME_CHECKS'
DEFAULT_FORMAL_POLICY = 'normal_first'
_REQUEST = ContextVar('traffic_replanning_checks', default=None)


class NormalChecksRejected(RuntimeError):
    """A typed request to retry selection, never a technical-error catch-all."""
    def __init__(self, reason, report=None):
        super().__init__(reason)
        self.reason = reason
        self.report = report or {}


def mode(value=None):
    value = os.environ.get(ENV, 'enforce') if value is None else value
    if value not in ('enforce', 'disabled', 'normal_first'):
        raise ValueError(f'Unknown extra_runtime_checks policy: {value!r}')
    return value


def extra_checks_disabled():
    state = _REQUEST.get()
    return mode() == 'disabled' or bool(state and state['relaxed'])


def can_relax():
    return mode() == 'normal_first' and _REQUEST.get() is not None and not extra_checks_disabled()


def relax(reason, *, stage, failure_type=None):
    state = _REQUEST.get()
    if mode() != 'normal_first' or state is None:
        raise RuntimeError('Relaxation requires an explicit normal_first request scope')
    state['relaxed'] = True
    item = dict(reason=str(reason), stage=str(stage), failure_type=failure_type)
    if item not in state['reasons']:
        state['reasons'].append(item)


@contextmanager
def request_scope(record=None):
    """Thread/task local; every new replan starts with normal checks again."""
    state = dict(relaxed=False, reasons=[])
    if record is not None:
        if record.get('mode') != mode() or record.get('version') != VERSION:
            raise ValueError('Publication check policy differs from service configuration')
        state = dict(relaxed=bool(record.get('relaxed')), reasons=list(record.get('relaxation_reasons', [])))
        if state['relaxed'] and mode() == 'enforce':
            raise ValueError('Enforced publication cannot request relaxation')
    token = _REQUEST.set(state)
    try:
        yield state
    finally:
        _REQUEST.reset(token)


def replanning_checks(function):
    @wraps(function)
    def wrapped(*args, **kwargs):
        with request_scope():
            return function(*args, **kwargs)
    return wrapped


def policy_record():
    state = _REQUEST.get() or {}
    return dict(version=VERSION, mode=mode(), extra_checks_enforced=not extra_checks_disabled(),
                relaxed=extra_checks_disabled(), effective_mode='disabled' if extra_checks_disabled() else 'enforce',
                relaxation_reasons=list(state.get('reasons', [])),
                reset_to_normal_next_replan=mode() == 'normal_first',
                retained=['finite_data', 'shape_identity_timestamp', 'actual_history',
                          'model_dynamics_integration', 'event_transaction',
                          'official_collision_stop', 'official_evaluation'])


def verify_request(payload):
    requested = mode(payload.get('extra_runtime_checks', 'enforce'))
    if requested != mode():
        raise ValueError('Traffic server/worker extra_runtime_checks mismatch')
