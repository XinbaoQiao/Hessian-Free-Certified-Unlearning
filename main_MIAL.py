# PyTorch implementation of
# https://github.com/tensorflow/privacy/blob/master/research/mi_lira_2021/inference.py
#
# author: Chenxiang Zhang (orientino)
import os
import numpy as np
from torch.nn import functional as F
import torch
import copy
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from torch.utils.data import DataLoader, ConcatDataset
from utils.options import args_parser
from utils.subset import reduce_dataset_size, get_non_overlapping_subsets, ordered_targets
from utils.checkpoints import model_path
from models.load_datasets import load_dataset
from models.load_models import load_model
from tqdm import tqdm
import functools
import scipy.stats
from sklearn.metrics import auc, roc_curve



###############################################################################
#                               SHADOW                                        #
###############################################################################

def run(args, dataset_train, dataset_test, net_shadow, shadow_id):
    size = len(dataset_train)
    if args.n_shadows is not None:
        np.random.seed(0)
        keep = np.random.uniform(0, 1, size=(args.n_shadows, size))
        order = keep.argsort(0)
        keep = order < int(args.pkeep * args.n_shadows)
        keep = np.array(keep[shadow_id], dtype=bool)
        keep = keep.nonzero()[0]
    else:
        keep = np.random.choice(size, size=int(args.pkeep * size), replace=False)
        keep.sort()
    keep_bool = np.full((size), False)
    keep_bool[keep] = True
    dataset_train = torch.utils.data.Subset(dataset_train, keep)
    train_dl = DataLoader(dataset_train, batch_size=args.batch_size, shuffle=False)
    test_dl = DataLoader(dataset_test, batch_size=args.bs, shuffle=False)

    # Model
    m = net_shadow.to(args.device)

    optim = torch.optim.SGD(m.parameters(), lr=args.MIAlr,  weight_decay=args.regularization)
    sched = torch.optim.lr_scheduler.StepLR(optim, step_size=1, gamma=args.lr_decay)
    # sched = torch.optim.lr_scheduler.CosineAnnealingLR(optim, T_max=args.MIAepochs)

    # Train
    for i in range(args.MIAepochs):
        m.train()
        pbar = tqdm(train_dl)
        for itr, (x, y) in enumerate(pbar):
            x, y = x.to(args.device), y.to(args.device)

            loss = F.cross_entropy(m(x), y)

            pbar.set_postfix_str(f"loss: {loss:.2f}")
            optim.zero_grad()
            loss.backward()
            optim.step()
        sched.step()

    print(f"[test] acc_test: {get_acc(args, m, test_dl):.4f}")

    return keep_bool


@torch.no_grad()
def get_acc(args, model, dl):
    model.eval()
    acc = []
    for x, y in dl:
        x, y = x.to(args.device), y.to(args.device)
        acc.append(torch.argmax(model(x), dim=1) == y)
    acc = torch.cat(acc)
    acc = torch.sum(acc) / len(acc)

    return acc.item()


###############################################################################
#                               QUERY                                        #
###############################################################################

@torch.no_grad()
def query(args, net, loader, n_queries):
    net.eval()
    predictions = []
    for _ in range(n_queries):
        predictions.append(torch.cat([net(x.to(args.device)).cpu() for x, _ in loader]))
    return torch.stack(predictions, dim=1).numpy()


def score_logits(opredictions, labels):
    """Score predictions against the label of each queried example."""
    # Be exceptionally careful.
    # Numerically stable everything, as described in the paper.
    predictions = opredictions.astype(np.float64)
    predictions -= np.max(predictions, axis=-1, keepdims=True)
    predictions = np.exp(predictions)
    predictions = predictions / np.sum(predictions, axis=-1, keepdims=True)

    COUNT = predictions.shape[0]
    if len(labels) != COUNT:
        raise ValueError("Query count and label count differ")
    y_true = predictions[np.arange(COUNT), :, labels]

    print("mean acc", np.mean(predictions[:, 0, :].argmax(1) == labels))

    predictions[np.arange(COUNT), :, labels] = 0
    y_wrong = np.sum(predictions, axis=-1)

    logit = np.log(y_true + 1e-45) - np.log(y_wrong + 1e-45)
    return logit


def sweep(score, x):
    """
    Compute a ROC curve and then return the FPR, TPR, AUC, and ACC.
    """
    fpr, tpr, _ = roc_curve(x, -score)
    acc = np.max(1 - (fpr + (1 - tpr)) / 2)
    return fpr, tpr, auc(fpr, tpr), acc


def generate_ours(keep, scores, check_keep, check_scores, in_size=100000, out_size=100000, fix_variance=False):
    """
    Fit a two predictive models using keep and scores in order to predict
    if the examples in check_scores were training data or not, using the
    ground truth answer from check_keep.
    """
    dat_in = []
    dat_out = []
    print(scores.shape)
    print(keep.shape)
    print(check_keep.shape)
    print(check_scores.shape)

    for j in range(scores.shape[1]):
        dat_in.append(scores[keep[:, j], j, :])
        dat_out.append(scores[~keep[:, j], j, :])

    in_size = min(min(map(len, dat_in)), in_size)
    out_size = min(min(map(len, dat_out)), out_size)

    dat_in = np.array([x[:in_size] for x in dat_in])
    dat_out = np.array([x[:out_size] for x in dat_out])

    mean_in = np.median(dat_in, 1)
    mean_out = np.median(dat_out, 1)

    if fix_variance:
        std_in = np.std(dat_in)
        std_out = np.std(dat_out)
    else:
        std_in = np.std(dat_in, 1)
        std_out = np.std(dat_out, 1)

    prediction = []
    answers = []
    for ans, sc in zip(check_keep, check_scores):
        pr_in = -scipy.stats.norm.logpdf(sc, mean_in, std_in + 1e-30)
        pr_out = -scipy.stats.norm.logpdf(sc, mean_out, std_out + 1e-30)
        score = pr_in - pr_out

        prediction.extend(score.mean(1))
        answers.extend(ans)
    return prediction, answers


def generate_ours_offline(keep, scores, check_keep, check_scores, in_size=100000, out_size=100000, fix_variance=False):
    """
    Fit a single predictive model using keep and scores in order to predict
    if the examples in check_scores were training data or not, using the
    ground truth answer from check_keep.
    """
    dat_in = []
    dat_out = []
    for j in range(scores.shape[1]):
        dat_in.append(scores[keep[:, j], j, :])
        dat_out.append(scores[~keep[:, j], j, :])

    out_size = min(min(map(len, dat_out)), out_size)

    dat_out = np.array([x[:out_size] for x in dat_out])

    mean_out = np.median(dat_out, 1)

    if fix_variance:
        std_out = np.std(dat_out)
    else:
        std_out = np.std(dat_out, 1)

    prediction = []
    answers = []
    for ans, sc in zip(check_keep, check_scores):
        score = scipy.stats.norm.logpdf(sc, mean_out, std_out + 1e-30)

        prediction.extend(score.mean(1))
        answers.extend(ans)
    return prediction, answers


def generate_global(keep, scores, check_keep, check_scores):
    """
    Use a simple global threshold sweep to predict if the examples in
    check_scores were training data or not, using the ground truth answer from
    check_keep.
    """
    prediction = []
    answers = []
    for ans, sc in zip(check_keep, check_scores):
        prediction.extend(-sc.mean(1))
        answers.extend(ans)

    return prediction, answers


def do_plot(fn, keep, scores, ntest, keep_target, scores_target, legend="", metric="auc", sweep_fn=sweep, **plot_kwargs):
    """
    Generate the ROC curves by using ntest models as test models and the rest to train.
    """

    # prediction, answers = fn(keep[:-ntest], scores[:-ntest], keep[-ntest:], scores[-ntest:])
    prediction, answers = fn(keep, scores,  keep_target , scores_target)

    fpr, tpr, auc, acc = sweep_fn(np.array(prediction), np.array(answers, dtype=bool))

    # low = tpr[np.where(fpr < 0.01)[0][-1]]   ## 1% FPR

    # print("Attack %s   AUC %.4f, Accuracy %.4f, TPR@1%%FPR of %.4f" % (legend, auc, acc, low))

    metric_text = ""
    if metric == "auc":
        metric_text = "auc=%.4f" % auc
    elif metric == "acc":
        metric_text = "acc=%.4f" % acc  

    plt.plot(fpr, tpr, label=legend + metric_text, **plot_kwargs)
    return (acc, auc)


def fig_fpr_tpr(args, scores, keep, scores_list, keep_list, labels):
    plt.figure(figsize=(4, 3))

    for scores_target, keep_target, label in zip(scores_list, keep_list, labels):
        do_plot(functools.partial(generate_ours), keep, scores, 1,keep_target, scores_target,label + "\n", metric="auc")

    # do_plot(generate_ours, keep, scores, 1, "Ours (online)\n", metric="auc")
    # do_plot(functools.partial(generate_ours, fix_variance=True), keep, scores, 1, "Ours (online, fixed variance)\n", metric="auc")
    # do_plot(functools.partial(generate_ours_offline), keep, scores, 1, "HF\n", metric="AUC")
    # do_plot(functools.partial(generate_ours_offline, fix_variance=True), keep, scores, 1, "Ours (offline, fixed variance)\n", metric="auc")

    # do_plot(generate_global, keep, scores, 1, "Global threshold\n", metric="auc")

    # plt.semilogx()
    # plt.semilogy()
    plt.xlim(0, 1)
    plt.ylim(0, 1)
    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.plot([0, 1], [0, 1], ls="--", color="gray")
    plt.subplots_adjust(bottom=0.18, left=0.18, top=0.96, right=0.96)
    plt.legend(fontsize=8)
    rootpath = './results/MIAL/'
    filename = model_path(args, "Proposed").with_suffix(".png").name
    output_file_path = os.path.expanduser(os.path.join(rootpath, filename))
    os.makedirs(rootpath, exist_ok=True)
    plt.savefig(output_file_path)


def evaluate(args):
    dataset_train, dataset_test, args.num_classes = load_dataset(args, full=True)
    members = reduce_dataset_size(dataset_train, args.num_dataset, args.seed)
    if len(members) < len(dataset_train):
        nonmembers = get_non_overlapping_subsets(
            dataset_train, members, len(dataset_train) - len(members), args.seed)
    else:
        # A full training split has no unused IDs. Use its held-out split.
        nonmembers = dataset_test
    if not len(members) or not len(nonmembers):
        raise ValueError("MIA-L requires both members and nonmembers")
    data = ConcatDataset([members, nonmembers])
    loader = DataLoader(data, batch_size=args.batch_size, shuffle=False)
    labels = ordered_targets(data).cpu().numpy()
    membership = np.arange(len(data)) < len(members)
    net = load_model(members[0][0].shape, args)
    methods = ["Original", "Proposed", "Retrain"]
    for method in ("IJ", "NU"):
        if model_path(args, method).is_file():
            methods.append(method)
    for method in methods:
        if not model_path(args, method).is_file():
            raise FileNotFoundError(model_path(args, method))

    scores, keep = [], []
    for i in range(args.n_shadows):
        shadow = copy.deepcopy(net)
        keep.append(run(args, data, dataset_test, net_shadow=shadow, shadow_id=i))
        scores.append(score_logits(query(args, shadow, loader, args.n_queries), labels))
        del shadow
    targets = []
    for method in methods:
        # A saved HF application model already contains its release noise.
        net.load_state_dict(torch.load(model_path(args, method), map_location=args.device))
        targets.append(score_logits(query(args, net, loader, 1), labels)[None])
    fig_fpr_tpr(args, np.asarray(scores), np.asarray(keep), targets,
                [membership[None]] * len(methods), methods)


if __name__ == '__main__':
    args = args_parser()
    args.n_queries = 2
    args.MIAepochs = 30
    args.n_shadows = 16
    args.MIAlr = 0.05
    args.pkeep = 0.5
    evaluate(args)
