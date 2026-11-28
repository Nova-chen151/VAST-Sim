"""Explicit background-pair acceptance policy; ego rules remain independent."""

POLICY_VERSION = 'background_pair_diagnostic_only_v1_20261027'


def background_clearance_policy(value='enforce'):
    if value not in ('enforce', 'diagnostic_only'):
        raise ValueError('Unsupported background_clearance_policy: ' + repr(value))
    return value
