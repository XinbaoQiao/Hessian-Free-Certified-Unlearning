"""Dense small-model baselines, Eqs. (15) and (16)."""
import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader, Subset


def _flat(grads):
    return torch.cat([g.reshape(-1) for g in grads])


def _penalty(params, regularization):
    return 0.5 * regularization * sum(p.square().sum() for p in params)


def compute_hessian(args, model, Dataset2recollect, indices):
    """Mean Hessian at the original model with a single diagonal damping term."""
    if not len(indices):
        raise ValueError("The Hessian requires at least one example")
    model.eval()
    params = tuple(model.parameters())
    size = sum(p.numel() for p in params)
    hessian = params[0].new_zeros(size, size)
    data = Subset(Dataset2recollect, indices)
    for x, y, *_ in DataLoader(data, batch_size=args.batch_size):
        loss = F.cross_entropy(model(x.to(args.device)), y.to(args.device), reduction="sum")
        loss = loss + len(y) * _penalty(params, args.regularization)
        gradient = _flat(torch.autograd.grad(loss, params, create_graph=True))
        for row, entry in enumerate(gradient):
            hessian[row].add_(_flat(torch.autograd.grad(entry, params, retain_graph=row + 1 < size)))
    hessian.div_(len(indices))
    hessian.diagonal().add_(args.damping_factor)
    return hessian


def compute_gradient_unlearn(args, model, forget_dataset):
    """Sum, not mean, of the gradients of the deleted examples."""
    model.eval()
    params = tuple(model.parameters())
    result = params[0].new_zeros(sum(p.numel() for p in params))
    for x, y, *_ in DataLoader(forget_dataset, batch_size=args.batch_size):
        loss = F.cross_entropy(model(x.to(args.device)), y.to(args.device), reduction="sum")
        loss = loss + len(y) * _penalty(params, args.regularization)
        result.add_(_flat(torch.autograd.grad(loss, params)))
    return result


def newton_update(h_all, h_forget, gradient_sum, n, m):
    if not 0 < m < n:
        raise ValueError("Newton step requires 0 < num_forget < training size")
    # n H_D - m H_U = (n - m) H_retain, including the single damping term.
    system = h_all.mul(n).add_(h_forget, alpha=-m)
    return torch.linalg.solve(system, gradient_sum)


@torch.no_grad()
def add_flat_update(model, delta):
    params = tuple(model.parameters())
    if delta.ndim != 1 or delta.numel() != sum(p.numel() for p in params):
        raise ValueError("Update length must match the flattened parameter vector")
    offset = 0
    for param in params:
        end = offset + param.numel()
        param.add_(delta[offset:end].view_as(param))
        offset = end
