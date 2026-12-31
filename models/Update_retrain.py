#!/usr/bin/env python
# -*- coding: utf-8 -*-
# Python version: 3.6

import torch
from torch import nn, autograd
import numpy as np
from torch.utils.data import DataLoader, Dataset
import random


class DatasetSplit(Dataset):
    def __init__(self, dataset):
        self.dataset = dataset
        self.all_indices = list(range(len(dataset)))

    def __len__(self):
        return len(self.dataset)

    def __getitem__(self, item):
        image, label = self.dataset[item]
        return image, label, self.all_indices[item]


def train(step,args, net, dataset,learning_rate,indices_to_unlearn=()):
    # Ensure reproducibility of results, which may lead to a slight decrease in performance as it disables some optimizations.
    # torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)
    torch.cuda.manual_seed(args.seed)

    args = args
    loss_func = nn.CrossEntropyLoss()
    lr=learning_rate
    optimizer = torch.optim.SGD(net.parameters(), lr=lr)
    scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=1, gamma=args.lr_decay)
    dataloader = DataLoader(DatasetSplit(dataset), batch_size=args.batch_size, shuffle=True)

    loss=0
    forgotten = set(map(int, indices_to_unlearn))
    for batch_idx, (images, labels, indices) in enumerate(dataloader):
        optimizer.zero_grad(set_to_none=True)
        keep = [i for i, idx in enumerate(indices.tolist()) if idx not in forgotten]
        net.eval()
        if keep:
            logits = net(images[keep].to(args.device))
            loss = loss_func(logits, labels[keep].to(args.device))
            for param in net.parameters():
                loss = loss + 0.5 * args.regularization * param.square().sum()
            # Eq. (5) keeps the original batch denominator, even for a short tail.
            loss = loss * (len(keep) / len(indices))
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), args.clip)
        else:
            loss = torch.zeros((), device=args.device)
        # A completely removed batch has zero update but consumes a schedule step.
        optimizer.step()
        scheduler.step()
        lr = scheduler.get_last_lr()[0]
        step +=1
        
    return net.state_dict(), loss, lr,step


def train_1(step,args, net, dataset,learning_rate):
    # Ensure reproducibility of results, which may lead to a slight decrease in performance as it disables some optimizations.
    # torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)
    torch.cuda.manual_seed(args.seed)

    args = args
    loss_func = nn.CrossEntropyLoss()
    lr=learning_rate
    optimizer = torch.optim.SGD(net.parameters(), lr=lr)
    scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=1, gamma=args.lr_decay)
    dataloader = DataLoader(DatasetSplit(dataset), batch_size=args.batch_size, shuffle=True)

    loss=0
    # info= infomation
    for batch_idx, (images, labels, indices) in enumerate(dataloader):
        optimizer.zero_grad()
        net.eval()
        # # save sample idx in batch
        images, labels = images.to(args.device), labels.to(args.device)
        net.zero_grad()
        log_probs = net(images)
        loss = loss_func(log_probs, labels)
        for param in net.parameters():
            loss += 0.5 * args.regularization * (param * param).sum()
        net.train()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(parameters=net.parameters(), max_norm=args.clip, norm_type=2)
        optimizer.step()
        scheduler.step()
        lr = scheduler.get_last_lr()[0]
        del images, labels, log_probs
        print("     Step {:3d}     Batch {:3d}, Batch Size: {:3d}, Trainning Loss: {:.2f}".format(step,batch_idx,dataloader.batch_size,loss))
        step +=1        
    return net.state_dict(), loss, lr,step
