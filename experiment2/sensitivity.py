"""Blockwise Hutchinson, from tdii-girls-project-local-blockwise.ipynb, cell 7."""
import math
import warnings
from contextlib import contextmanager

import torch
from torch.nn import functional as F

from .state import preserve_rng, unwrap


def parameter_blocks(model):
    """Partition exactly the parameters visited by upstream named_parameters().

    Shared tensors are assigned to their first direct owner (once); BN running
    statistics are excluded. Frozen tensors remain included: upstream noises them.
    """
    model = unwrap(model)
    blocks, owners, seen = {}, {}, set()
    for module_name, module in model.named_modules():
        for local_name, p in module.named_parameters(recurse=False):
            if id(p) in seen:
                continue
            seen.add(id(p))
            blocks.setdefault(module_name, []).append(p)
            owners[id(p)] = module_name
    expected = {id(p) for p in model.parameters()}
    if not expected or expected != seen:
        raise ValueError('Parameter partition does not match upstream noise parameters')
    return blocks, {name: owners[id(p)] for name, p in model.named_parameters()}


@contextmanager
def analysis_mode(model):
    modes = [(m, m.training) for m in model.modules()]
    flags = [(p, p.requires_grad) for p in model.parameters()]
    with preserve_rng():
        try:
            model.eval().requires_grad_(True)
            yield
        finally:
            for p, flag in flags:
                p.requires_grad_(flag)
            for module, mode in modes:
                module.training = mode


@torch.enable_grad()
def layer_sensitivity_blockwise(model, loader, probes=128, seed=0):
    """Estimate Tr(H_ll) using layer-local Rademacher vectors and HVPs.

    Notebook algorithm for ALL parameter blocks; preserve Experiment 2's state
    isolation, shared/frozen parameter mapping and list-of-records interface.
    """
    if probes < 2:
        raise ValueError('At least two probes are required for an SE estimate')
    model = unwrap(model)
    blocks, _ = parameter_blocks(model)
    device = next(model.parameters()).device
    scores = torch.zeros(probes, len(blocks), device=device, dtype=torch.float64)
    n = 0
    with analysis_mode(model):
        for images, labels in loader:
            images, labels = images.to(device), labels.to(device)
            loss = F.cross_entropy(model(images), labels, reduction='sum')
            for l, group in enumerate(blocks.values()):
                params = tuple(group)
                gradients = torch.autograd.grad(loss, params, create_graph=True,
                                                retain_graph=True, allow_unused=True)
                active = [(g, i) for i, g in enumerate(gradients) if g is not None and g.requires_grad]
                # Exactly the notebook's per-layer stream, repeated across batches.
                generator = torch.Generator(device=device).manual_seed(seed + l)
                for k in range(probes):
                    z = tuple(torch.empty_like(p).bernoulli_(0.5, generator=generator).mul_(2).sub_(1)
                              for p in params)
                    if active:
                        hz = torch.autograd.grad(tuple(g for g, _ in active), params,
                                                 grad_outputs=tuple(z[i] for _, i in active),
                                                 retain_graph=True, allow_unused=True)
                    else:
                        hz = (None,) * len(params)
                    scores[k, l] += sum((zi * hzi).sum(dtype=torch.float64)
                                        for zi, hzi in zip(z, hz) if hzi is not None)
                del gradients, active, hz, z
            del loss
            n += labels.numel()
            print(f'Sensitivity: {n} images, {probes} probes', flush=True)
    if not n:
        raise ValueError('Empty sensitivity sample')
    estimates = scores.cpu() / n
    means = estimates.mean(0)
    errors = estimates.std(0, unbiased=True) / math.sqrt(probes)
    return [dict(layer=name, d_l=sum(p.numel() for p in group), S_l=float(means[i]), SE=float(errors[i]))
            for i, (name, group) in enumerate(blocks.items())]


# Keep the existing orchestrator/import interface and output schema unchanged.
layer_sensitivity = layer_sensitivity_blockwise


def coefficients(rows):
    """No abs, epsilon, clipping or energy matching in the scientific method."""
    bad = [r for r in rows if not all(math.isfinite(r[k]) for k in ('S_l', 'SE'))
           or r['S_l'] <= 0 or r['SE'] < 0]
    if bad:
        raise ValueError('Nonpositive/nonfinite traces or invalid SE. '
                         'No automatic stabilization. Layers: ' + str(bad))
    unresolved = [r for r in rows if r['S_l'] <= 2 * r['SE']]
    if unresolved:
        warnings.warn('Low-reliability trace estimates (S_l <= 2 SE); continuing with '
                      'unchanged coefficients. Consider increasing probes. Layers: '
                      + str(unresolved), RuntimeWarning, stacklevel=2)
    s_mean = sum(r['S_l'] for r in rows) / len(rows)
    raw = [math.sqrt(s_mean / r['S_l']) for r in rows]
    k_mean = sum(raw) / len(raw)
    result = [dict(r, k_raw=k, k_normalized=k / k_mean) for r, k in zip(rows, raw)]
    if not math.isclose(sum(r['k_normalized'] for r in result) / len(result), 1., abs_tol=1e-12):
        raise ValueError('Arithmetic normalization failed')
    return result


def parameter_scales(model, rows=None):
    blocks, mapping = parameter_blocks(model)
    if rows is None:
        return {name: 1. for name in mapping}
    expected = {name: sum(p.numel() for p in group) for name, group in blocks.items()}
    if len(rows) != len(expected) or {r['layer']: r['d_l'] for r in rows} != expected:
        raise ValueError('Coefficient names/dimensions differ from current model')
    by_layer = {r['layer']: r['k_normalized'] for r in rows}
    if not all(math.isfinite(k) and k > 0 for k in by_layer.values()):
        raise ValueError('Invalid noise coefficients')
    if not math.isclose(sum(by_layer.values()) / len(by_layer), 1., abs_tol=1e-10):
        raise ValueError('Coefficient arithmetic mean differs from 1')
    return {name: by_layer[layer] for name, layer in mapping.items()}
