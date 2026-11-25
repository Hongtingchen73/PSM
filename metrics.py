"""Class-incremental and calibration metrics from the seed-1 experiment."""

import math

import torch


def probability_metrics(logits, targets, bins):
    logp = logits.log_softmax(-1)
    probs = logp.exp()
    confidence, pred = probs.max(-1)
    correct = pred==targets
    brier = (probs-torch.nn.functional.one_hot(targets,probs.shape[1])).square().sum(-1).mean().item()
    reliability, ece = [],0.
    for i in range(bins):
        mask = (confidence>=i/bins)&(confidence<((i+1)/bins) if i<bins-1 else confidence<=1)
        count = int(mask.sum())
        acc = correct[mask].double().mean().item() if count else None
        conf = confidence[mask].mean().item() if count else None
        reliability.append({'lower':i/bins,'upper':(i+1)/bins,'count':count,'accuracy':acc,'confidence':conf})
        if count: ece += count/len(targets)*abs(acc-conf)
    return {'nll':-logp[torch.arange(len(targets)),targets].mean().item(),'brier':brier,'ece':ece,'reliability_bins':reliability}


def task_diagnostic(predictions, labels, count, method):
    per_task, confusion = {}, torch.zeros(count, count, dtype=torch.long)
    for j in range(count):
        mask = labels == j
        n = int(mask.sum())
        per_task[str(j)] = {'count': n, 'accuracy': (predictions[mask] == j).double().mean().item()*100 if n else None}
        confusion[j] = torch.bincount(predictions[mask], minlength=count)
    return {'method': method, 'count': len(labels),
            'accuracy': (predictions == labels).double().mean().item()*100,
            'per_task': per_task, 'confusion': confusion.tolist()}


def evaluate_scores(logits, labels, boundaries, column_labels, *, temperature=1., bins=15):
    if not math.isfinite(temperature) or temperature <= 0:
        raise ValueError('Temperature must be finite and positive')
    logits, labels = logits.double().cpu(),torch.as_tensor(labels,dtype=torch.long)
    columns = torch.tensor(column_labels,dtype=torch.long)
    if logits.ndim!=2 or len(labels)!=len(logits) or not len(labels) or logits.shape[1]!=len(columns) or not torch.isfinite(logits).all():
        raise ValueError('Evaluation requires nonempty finite N x C scores and labels')
    if sorted(column_labels)!=list(range(boundaries[-1])) or len(set(column_labels))!=len(column_labels):
        raise ValueError('Columns must contain every seen class exactly once')
    lookup = {v:i for i,v in enumerate(column_labels)}
    targets = torch.tensor([lookup[int(y)] for y in labels])
    pred = columns[logits.argmax(-1)]
    correct = pred==labels
    topk = columns[logits.topk(min(5,len(columns)),dim=-1).indices]
    per_class = {str(i):float(correct[labels==i].double().mean()*100) for i in column_labels if (labels==i).any()}
    per_task = {}
    edges = torch.tensor(boundaries[1:-1])
    task_labels = torch.bucketize(labels,edges,right=True)
    calibrated_logits = logits/temperature
    probabilities = calibrated_logits.softmax(-1)
    task_probs = torch.stack([probabilities[:,(columns>=lo)&(columns<hi)].sum(-1) for lo,hi in zip(boundaries[:-1],boundaries[1:])],-1)
    task_pred = task_probs.argmax(-1)
    class_task_pred = torch.bucketize(pred, edges, right=True)
    for j in range(len(boundaries)-1):
        mask = task_labels==j
        n = int(mask.sum())
        per_task[str(j)] = {'count':n,'accuracy':correct[mask].double().mean().item()*100 if n else None}
    old = labels < boundaries[-2]
    predicted_old = pred < boundaries[-2]
    errors = {'old_correct':int((old&correct).sum()), 'old_to_old':int((old&~correct&predicted_old).sum()),
              'old_to_new':int((old&~predicted_old).sum()), 'new_correct':int((~old&correct).sum()),
              'new_to_new':int((~old&~correct&~predicted_old).sum()), 'new_to_old':int((~old&predicted_old).sum())}
    grouped = {name:{'count':int(mask.sum()),'accuracy':correct[mask].double().mean().item()*100 if mask.any() else None,
                     'raw':probability_metrics(logits[mask],targets[mask],bins) if mask.any() else None,
                     'calibrated':probability_metrics(calibrated_logits[mask],targets[mask],bins) if mask.any() else None}
               for name,mask in [('old',old),('new',~old)]}
    return {'count':len(labels),'top1':correct.double().mean().item()*100,
            'top5':(topk==labels[:,None]).any(-1).double().mean().item()*100,
            'macro':sum(per_class.values())/len(per_class),'per_class':per_class,'per_task':per_task,
            'predictions':pred.tolist(),'errors':errors,'groups':grouped,
            'raw':probability_metrics(logits,targets,bins),'calibrated':probability_metrics(calibrated_logits,targets,bins),
            'temperature':temperature,
            'task_from_class': task_diagnostic(class_task_pred, task_labels, len(boundaries)-1,
                                               'task_of_argmax_class'),
            'task_calibrated_probability': task_diagnostic(task_pred, task_labels, len(boundaries)-1,
                                                           'argmax_sum_softmax_scores_over_temperature')}
