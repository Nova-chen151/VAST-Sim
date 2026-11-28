"""Try normally road-qualified native joint candidates before height relaxation."""
import torch
from alpasim_trafficsim.grpc.pipeline.laneline_elevation import HeightAssociationUnavailable


def select_height_candidate(result, height_check):
    failures=[]
    for candidate in result['normal_candidates']:
        xy=torch.as_tensor(candidate['positions'],dtype=torch.float32)
        try:
            z,diagnostics=height_check(xy)
        except HeightAssociationUnavailable as exc:
            failures.append(dict(candidate_id=candidate['candidate_id'],reason=str(exc),diagnostics=exc.diagnostics))
            last=exc
            continue
        result.update(candidate_id=candidate['candidate_id'],positions=candidate['positions'],yaws=candidate['yaws'],
                      height_candidate_failures=failures)
        result['height_candidate_id']=candidate['candidate_id']
        return z,diagnostics
    result['height_candidate_failures']=failures
    if not failures:raise ValueError('No finite prepared RASTA candidates for publication')
    raise last
