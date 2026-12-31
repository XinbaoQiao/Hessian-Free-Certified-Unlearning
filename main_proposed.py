"""HF training and deletion for small models and the ResNet experiment."""
import random

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch
from torch.utils.data import Subset

from models.load_datasets import load_dataset
from models.load_models import load_model
from models.Update import train
from models.test import test_img
from utils.Approximator import apply_deletions
from utils.checkpoints import model_path, save_model
from utils.options import args_parser
from utils.perturbation import release_std
from utils.timing import now


def run(args, *, selected_only=False):
    dataset_train, dataset_test, args.num_classes = load_dataset(args)
    net = load_model(dataset_train[0][0].shape, args)
    if not 0 < args.num_forget < len(dataset_train):
        raise ValueError("Expected 0 < num_forget < training size")
    sigma = release_std(args, net)
    all_indices = range(len(dataset_train))
    indices_to_unlearn = random.Random(args.seed).sample(all_indices, args.num_forget)
    deleted = set(indices_to_unlearn)
    forget_dataset = Subset(dataset_train, indices_to_unlearn)
    remain_dataset = Subset(dataset_train, [i for i in all_indices if i not in deleted])

    # The ResNet experiment conditions precomputation on the selected request.
    tracked = indices_to_unlearn if selected_only else all_indices
    vectors = dict.fromkeys(tracked)
    print("Tracked examples:", len(vectors), "of", len(dataset_train))
    acc_test, loss_test = [], []
    lr, step, elapsed = args.lr, 0, 0.0
    for epoch in range(args.epochs):
        start = now(args.device)
        lr, step = train(step, args, net, dataset_train, lr, vectors)
        elapsed += now(args.device) - start
        acc_t, loss_t = test_img(net, dataset_test, args)
        acc_test.append(acc_t.item())
        loss_test.append(loss_t)
        print(f"Epoch {epoch + 1}, testing accuracy: {acc_t:.2f}")
    print(f"Training with HF precomputation (s): {elapsed:.8f}")
    save_model(args, "Original", net)

    start = now(args.device)
    correction, net = apply_deletions(net, vectors, indices_to_unlearn,
                                      online=not selected_only, sigma=sigma)
    request_time = now(args.device) - start
    del vectors
    acc_t, loss_t = test_img(net, dataset_test, args)
    acc_test.append(acc_t.item())
    loss_test.append(loss_t)
    mode = "one batch" if selected_only else "sequential requests"
    print(f"HF removed {args.num_forget} ({mode}), testing accuracy: {acc_t:.2f}, "
          f"total request time (s): {request_time:.8f}, release std: {sigma}")
    save_model(args, "Proposed", net)
    path = model_path(args, "Proposed")
    correction_path = path.parent.parent / "Approximator" / path.name
    correction_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(correction, correction_path)

    for metric, values in (("acctest", acc_test), ("losstest", loss_test)):
        folder = path.parent.parent / metric
        folder.mkdir(parents=True, exist_ok=True)
        (folder / path.with_suffix(".dat").name).write_text(
            "".join(f"{value}\n" for value in values), encoding="utf-8")
        fig, ax = plt.subplots()
        ax.plot(values)
        ax.set_ylabel("test accuracy" if metric == "acctest" else "test loss")
        fig.savefig(folder / path.with_suffix(".png").name)
        plt.close(fig)
    for name, subset in (("forget", forget_dataset), ("remain", remain_dataset)):
        accuracy, loss = test_img(net, subset, args)
        for metric, value in (("acc", accuracy.item()), ("loss", loss)):
            folder = path.parent.parent / (metric + name)
            folder.mkdir(parents=True, exist_ok=True)
            (folder / path.with_suffix(".dat").name).write_text(f"{value}\n", encoding="utf-8")


if __name__ == "__main__":
    run(args_parser())
