"""Hessian-free deletion vectors for the actual SGD trajectory (Eqs. 9-10)."""
import copy

import torch
from torch.nn import functional as F


def step_vectors(model, images, labels, indices, lr, args, vectors):
    """Update tracked vectors in place, before the optimizer changes the weights.

    A None entry has never occurred and represents the zero vector. Reuse the
    training forward pass so the sample transform and model state are identical.
    """
    params = tuple(model.parameters())
    losses = F.cross_entropy(model(images), labels, reduction="none")
    penalty = 0.5 * args.regularization * sum(p.square().sum() for p in params)
    loss = losses.mean() + penalty
    grads = torch.autograd.grad(loss, params, create_graph=True)
    # Treat the batch clip multiplier as a fixed effective step size. When
    # clipping is active this is an approximation to the clipped dynamics.
    norm = torch.stack([g.detach().norm() for g in grads]).norm()
    scale = (args.clip / (norm + 1e-6)).clamp(max=1.0)
    eta = lr * scale

    # First propagate only the accumulated effect from previous steps.
    for previous in vectors.values():
        if previous is None:
            continue
        hvp = torch.autograd.grad(grads, params, grad_outputs=previous, retain_graph=True)
        for value, curvature in zip(previous, hvp):
            value.sub_(eta * curvature)

    # The current sample first encounters a propagation matrix at step t+1.
    for pos, index in enumerate(indices):
        if index not in vectors:
            continue
        if vectors[index] is None:
            vectors[index] = [torch.zeros_like(p) for p in params]
        direct = torch.autograd.grad(losses[pos] + penalty, params, retain_graph=True)
        for value, gradient in zip(vectors[index], direct):
            value.add_((eta / len(indices)) * gradient)
    return loss


@torch.no_grad()
def apply_deletions(model, vectors, indices, *, online, sigma=0.0):
    """Return the clean cumulative correction and the last released model.

    Small-model requests are processed one at a time. For ResNet one request
    removes the whole batch. Release noise never enters the next clean state.
    """
    if not indices or len(indices) != len(set(indices)):
        raise ValueError("Expected distinct, nonempty deletion indices")
    if any(vectors.get(i) is None for i in indices):
        raise ValueError("Missing precomputed vector for a requested sample")
    params = tuple(model.parameters())
    total = {j: torch.zeros_like(p) for j, p in enumerate(params)}
    for pos, index in enumerate(indices):
        for j, (p, delta) in enumerate(zip(params, vectors[index])):
            total[j].add_(delta)
            if online:
                p.add_(delta)
            elif pos == len(indices) - 1:
                p.add_(total[j])
        if online or pos == len(indices) - 1:
            released = model
            if sigma:
                released = copy.deepcopy(model)
                for p in released.parameters():
                    p.add_(torch.randn_like(p), alpha=sigma)
    return total, released
