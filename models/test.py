#!/usr/bin/env python
# -*- coding: utf-8 -*-
# @python: 3.6

import torch
from torch import nn
import random
import numpy as np
import torch.nn.functional as F
from utils.options import args_parser
from torch.autograd import Variable
from torch.utils.data import DataLoader,Dataset

class DatasetSplit(Dataset):
    def __init__(self, dataset):
        self.dataset = dataset
        self.all_indices = list(range(len(dataset)))

    def __len__(self):
        return len(self.dataset)

    def __getitem__(self, item):
        image, label = self.dataset[item]
        return image, label, self.all_indices[item]

def test_img(net_g, datatest, args):
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)
    torch.cuda.manual_seed(args.seed)
    net_g.eval()
    net_g.to(args.device)
    # testing
    total = 0
    test_loss = 0
    correct = 0
    data_loader = DataLoader(DatasetSplit(datatest), batch_size=args.bs)
    l = len(data_loader)
    for idx, (data, target, indices) in enumerate(data_loader):
        with torch.no_grad():
            # if torch.cuda.is_available() and args.gpu != -1:
            #     data, target = data.to(args.device), target.to(args.device)
            # else:
            #     data, target = data.cpu(), target.cpu()
            data, target = data.to(args.device), target.to(args.device)
            log_probs = net_g(data)
            # sum up batch loss
            test_loss += F.cross_entropy(log_probs, target, reduction='sum').item()
            # get the index of the max log-probability
            y_pred = log_probs.data.max(1, keepdim=True)[1]
            correct += y_pred.eq(target.data.view_as(y_pred)).long().cpu().sum()
    test_loss /= len(data_loader.dataset)
    accuracy = 100.00 * correct / len(data_loader.dataset)
    # print(test_loss)
    return accuracy, test_loss

@torch.no_grad()
def test_per_img(net_g, dataset, args, indices_to_test):
    """Return losses in the requested order and accuracy on those same IDs."""
    subset = torch.utils.data.Subset(dataset, list(map(int, indices_to_test)))
    if not len(subset):
        raise ValueError("No samples selected")
    net_g.eval()
    losses, correct = [], 0
    for data, target in DataLoader(subset, batch_size=args.bs, shuffle=False):
        target = target.to(args.device)
        logits = net_g(data.to(args.device))
        losses.extend(F.cross_entropy(logits, target, reduction="none").tolist())
        correct += (logits.argmax(dim=1) == target).sum().item()
    return 100.0 * correct / len(subset), losses
