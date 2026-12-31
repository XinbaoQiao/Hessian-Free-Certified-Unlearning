"""Training and HF precomputation share each batch before its SGD update."""
import random

import numpy as np
import torch
from torch.utils.data import DataLoader

from models.Update_retrain import DatasetSplit
from utils.Approximator import step_vectors


def train(step, args, net, dataset, learning_rate, vectors):
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    optimizer = torch.optim.SGD(net.parameters(), lr=learning_rate)
    scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=1, gamma=args.lr_decay)
    loader = DataLoader(DatasetSplit(dataset), batch_size=args.batch_size, shuffle=True)
    net.eval()
    for images, labels, indices in loader:
        optimizer.zero_grad()
        loss = step_vectors(net, images.to(args.device), labels.to(args.device),
                            indices.tolist(), optimizer.param_groups[0]["lr"], args, vectors)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), args.clip)
        optimizer.step()
        scheduler.step()
        step += 1
    return scheduler.get_last_lr()[0], step
