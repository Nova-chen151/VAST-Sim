import torch

def reduce(values, reduction='elementwise_mean'):
    if reduction in (None, 'none'):
        return values
    if reduction in ('sum',):
        return values.sum()
    return values.mean()
