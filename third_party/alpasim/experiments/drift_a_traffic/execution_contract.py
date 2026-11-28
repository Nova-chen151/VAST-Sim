"""Drift-A prediction horizon and certified execution interval."""

VERSION = 'drift_a_prefix_transaction_v1'
DT_US = 100_000
REPLAN_US = 500_000
CERTIFY_US = 1_000_000


def make_contract(anchor_us, source_end_us, execution_dt_us=DT_US):
    anchor_us, source_end_us = int(anchor_us), int(source_end_us)
    if execution_dt_us not in (DT_US, 266664):
        raise ValueError('Unsupported renderer execution grid')
    remaining = source_end_us - anchor_us
    # Off-grid final queries may interpolate up to the true recorded deadline,
    # with the enclosing prediction knot kept as interpolation support only.
    support = remaining if execution_dt_us == DT_US else remaining + DT_US - 1
    steps = min(CERTIFY_US // DT_US, support // DT_US)
    if remaining <= 0 or steps < 1:
        raise ValueError('No source-supported next execution step')
    until = min(source_end_us, anchor_us + steps * DT_US)
    return dict(version=VERSION, anchor_us=anchor_us, dt_us=DT_US,
                prediction_steps=20, certified_steps=steps,
                valid_until_us=until, source_end_us=source_end_us,
                next_replan_us=min(anchor_us+REPLAN_US, until),
                nominal_replan_us=REPLAN_US, nominal_certificate_us=CERTIFY_US,
                shortened_by_source_end=steps < CERTIFY_US // DT_US,
                unknown_prediction_tail_publishable=False,
                **({"execution_dt_us": execution_dt_us} if execution_dt_us != DT_US else {}))


def validate_contract(contract, anchor_us=None):
    if not isinstance(contract, dict) or contract.get('version') != VERSION:
        raise ValueError('Unsupported execution protocol')
    expected = make_contract(contract['anchor_us'], contract['source_end_us'],
                             contract.get('execution_dt_us', DT_US))
    if any(contract.get(k) != v for k, v in expected.items()):
        raise ValueError('Execution interval/configuration mismatch')
    if anchor_us is not None and contract['anchor_us'] != int(anchor_us):
        raise ValueError('Execution contract anchor mismatch')
    return contract


def certified_steps(data, horizon):
    contract = data.get('execution_contract')
    if contract is None:
        return int(horizon)  # explicit compatibility with frozen old requests
    validate_contract(contract)
    return min(int(horizon), int(contract['certified_steps']))


def require_query(contract, query_us):
    validate_contract(contract)
    if not contract['anchor_us'] < int(query_us) <= contract['valid_until_us']:
        raise ValueError('Query outside certified execution interval')
