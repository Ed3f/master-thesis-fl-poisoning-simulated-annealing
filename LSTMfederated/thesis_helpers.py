"""Self-contained helpers for clean-clone FL research attacks.

Only reads client-local model, local minibatches and provided snapshots.
No server or honest-client data interfaces exist in this module.
"""
from __future__ import annotations
from collections import OrderedDict
import numpy as np
import torch


def flatten_float_state(state):
    parts=[v.detach().reshape(-1).to(device='cpu',dtype=torch.float64)
           for v in state.values() if torch.is_tensor(v) and torch.is_floating_point(v)]
    if not parts:raise ValueError('No floating-point tensors in model state')
    return torch.cat(parts)


def _state_like(template, values):
    values=np.asarray(values,dtype=np.float64).reshape(-1)
    if not np.isfinite(values).all():raise ValueError('Nonfinite candidate model')
    result=OrderedDict();offset=0
    for k,v in template.items():
        if torch.is_tensor(v) and torch.is_floating_point(v):
            n=v.numel();piece=values[offset:offset+n];offset+=n
            if len(piece)!=n:raise ValueError('Candidate dimension mismatch')
            result[k]=torch.as_tensor(piece.copy(),dtype=v.dtype,device=v.device).reshape(v.shape)
        else:
            result[k]=v.detach().clone() if torch.is_tensor(v) else v
    if offset!=len(values):raise ValueError('Unexpected candidate coordinates')
    return result


def _unit(x):
    arr=np.asarray(x,dtype=np.float64).reshape(-1)
    n=float(np.linalg.norm(arr));return arr/n if n>1e-12 else np.zeros_like(arr)


def _local_batches(loader, *, seed=42, count=2):
    # Local data only. DataLoader can be iterated independently of training.
    # Fixed first N batches ensures reproducible and inexpensive calibration.
    batches=[]
    for batch in loader:
        if not isinstance(batch,(list,tuple)) or len(batch)<2:
            raise ValueError('Local DataLoader must yield (features, targets)')
        x,y=batch[0],batch[1]
        batches.append((x.detach().cpu(),y.detach().cpu()))
        if len(batches)>=max(1,int(count)):break
    if not batches:raise ValueError('Empty local loader')
    return batches


def _local_mse(model,batches):
    was_train=model.training;model.eval();losses=[]
    try:
        with torch.no_grad():
            for x,y in batches:
                output=model(x)
                if isinstance(output,(tuple,list)):output=output[0]
                y=y.to(output.dtype)
                if y.shape!=output.shape:
                    if y.numel()==output.numel():y=y.reshape(output.shape)
                    else:raise ValueError(f'MSE incompatible shapes: output={tuple(output.shape)}, target={tuple(y.shape)}')
                value=torch.mean((output-y)**2)
                if not torch.isfinite(value):raise ValueError('Nonfinite local MSE')
                losses.append(float(value.item()))
    finally:model.train(was_train)
    return float(np.mean(losses))
