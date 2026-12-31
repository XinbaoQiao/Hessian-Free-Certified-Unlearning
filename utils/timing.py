"""Measure completed work on the selected device."""
import time

import torch


def now(device):
    if torch.device(device).type == 'cuda':
        torch.cuda.synchronize(device)
    return time.perf_counter()
