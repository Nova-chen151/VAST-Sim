import torch

def stat_scores_multiple_classes(prediction, target, num_classes):
    prediction = prediction.reshape(-1).long()
    target = target.reshape(-1).long()
    tp=[]; fp=[]; tn=[]; fn=[]; sup=[]
    for cls in range(num_classes):
        p = prediction == cls; t = target == cls
        tp.append((p & t).sum()); fp.append((p & ~t).sum()); tn.append((~p & ~t).sum()); fn.append((~p & t).sum()); sup.append(t.sum())
    return tuple(torch.stack(x).float() for x in (tp, fp, tn, fn, sup))
