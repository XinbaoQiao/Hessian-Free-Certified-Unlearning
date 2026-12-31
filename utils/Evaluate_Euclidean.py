"""Compare matching unlearned checkpoints against retraining."""
from pathlib import Path

import torch

from utils.checkpoints import model_path


def parameter_distance(state, reference):
    if state.keys() != reference.keys():
        raise ValueError("Mismatched state dictionaries")
    squared = 0.0
    for name, value in state.items():
        if name.endswith(("running_mean", "running_var", "num_batches_tracked")):
            continue
        if value.shape != reference[name].shape:
            raise ValueError(f"Parameter shape mismatch: {name}")
        squared += (value.double() - reference[name].double()).square().sum().item()
    return squared ** 0.5


def _evaluate(args, optional):
    reference = torch.load(model_path(args, "Retrain"), map_location="cpu")
    lines = []
    for name in ("Proposed", *optional):
        path = model_path(args, name)
        if name in optional and not path.is_file():
            print(f"Skipped {name}. No matching checkpoint at {path}")
            continue
        distance = parameter_distance(torch.load(path, map_location="cpu"), reference)
        line = f"({name}) L2 norm difference: {distance}"
        print(line)
        lines.append(line)
    output = Path("results/Euclidean") / model_path(args, "Proposed").with_suffix(".txt").name
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("Euclidean distance saved to", output)


def Evaluate_Euclidean(args):
    _evaluate(args, ("IJ", "NU"))


def Evaluate_Euclidean_ResNet(args):
    _evaluate(args, ("Finetune", "NegGrad"))
