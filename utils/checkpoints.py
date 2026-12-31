"""Keep runs with different training or release settings separate."""
from pathlib import Path

import torch


def model_path(args, method):
    key = (f"{args.model}_{args.dataset}_n{args.num_dataset}_b{args.batch_size}_"
           f"e{args.epochs}_lr{args.lr}_decay{args.lr_decay}_reg{args.regularization}_"
           f"clip{args.clip}_seed{args.seed}")
    if method != "Original":
        key += f"_remove{args.num_forget}"
    if method in ("IJ", "NU"):
        key += f"_damp{args.damping_factor}"
    if method == "Proposed" and args.application:
        key += (f"_std{args.std}_rms{args.noise_l2_rms}_"
                f"bound{args.sensitivity}_eps{args.epsilon}_delta{args.delta}")
    return Path("log") / method / "Model" / f"{key}.pth"


def save_model(args, method, model):
    path = model_path(args, method)
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), path)
    print(f"Saved {method} model to {path}")
