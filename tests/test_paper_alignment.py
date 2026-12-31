"""CPU checks with explicit small reference calculations and no downloads."""
import copy
from types import SimpleNamespace
import unittest

import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import ConcatDataset, Subset, TensorDataset

from models.test import test_per_img as evaluate_images
from models.Update import train as train_hf
from models.Update_retrain import train as retrain
from utils.Approximator import apply_deletions, step_vectors
from utils.Evaluate_Euclidean import parameter_distance
from utils.NU import add_flat_update, compute_gradient_unlearn, compute_hessian, newton_update
from utils.perturbation import release_std
from utils.subset import get_non_overlapping_subsets, ordered_targets, reduce_dataset_size


def flat(tensors):
    return torch.cat([p.reshape(-1) for p in tensors])


class PaperAlignment(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(7)
        self.net = nn.Linear(2, 2).double()
        self.x = torch.tensor([[2., 1.], [-1., 2.], [.3, -.4], [-.8, .2]], dtype=torch.double)
        self.y = torch.tensor([0, 1, 1, 0])
        self.dataset = TensorDataset(self.x, self.y)
        self.args = SimpleNamespace(seed=7, device="cpu", regularization=.13,
                                    damping_factor=.01, batch_size=3, lr_decay=.8, clip=100.)
        self.theta = flat(self.net.parameters()).detach().requires_grad_()

    def objective(self, theta, ids):
        logits = F.linear(self.x[ids], theta[:4].view(2, 2), theta[4:])
        return F.cross_entropy(logits, self.y[ids]) + .065 * theta.square().sum()

    def hessian(self, ids):
        return torch.autograd.functional.hessian(lambda t: self.objective(t, ids), self.theta)

    def gradient(self, ids):
        return torch.autograd.grad(self.objective(self.theta, ids), self.theta)[0]

    def test_ns_ij_multi_delete_and_full_coordinate_writeback(self):
        h_all = compute_hessian(self.args, self.net, self.dataset, range(4))
        h_forget = compute_hessian(self.args, self.net, self.dataset, [0, 2])
        grads = compute_gradient_unlearn(self.args, self.net, Subset(self.dataset, [0, 2]))
        damping = .01 * torch.eye(6, dtype=torch.double)
        ref_all = self.hessian([0, 1, 2, 3]) + damping
        ref_sum = self.gradient([0]) + self.gradient([2])
        torch.testing.assert_close(h_all, ref_all)
        torch.testing.assert_close(grads, ref_sum)
        ns = newton_update(h_all, h_forget, grads, 4, 2)
        ij = torch.linalg.inv(h_all).mv(grads) / 4
        for update, reference in (
            (ns, torch.linalg.solve(self.hessian([1, 3]) + damping, ref_sum) / 2),
            (ij, torch.linalg.solve(ref_all, ref_sum) / 4),
        ):
            model = copy.deepcopy(self.net)
            add_flat_update(model, update)
            torch.testing.assert_close(flat(model.parameters()), self.theta + reference)
            self.assertFalse(torch.allclose(model(self.x).softmax(1), self.net(self.x).softmax(1)))
        with self.assertRaises(ValueError):
            add_flat_update(self.net, ns[:-1])

    def test_hf_propagates_only_old_contributions(self):
        vectors = {0: None, 3: None}
        step_vectors(self.net, self.x[:2], self.y[:2], [0, 1], .1, self.args, vectors)
        first = .05 * self.gradient([0])
        torch.testing.assert_close(flat(vectors[0]), first)
        self.assertIsNone(vectors[3])
        ids = [0, 2, 3]
        step_vectors(self.net, self.x[ids], self.y[ids], ids, .06, self.args, vectors)
        expected = first - .06 * self.hessian(ids).mv(first) + .02 * self.gradient([0])
        torch.testing.assert_close(flat(vectors[0]), expected)
        torch.testing.assert_close(flat(vectors[3]), .02 * self.gradient([3]))

    def test_one_step_exact_retrain_and_hf_agree(self):
        self.args.batch_size = 9
        vectors = dict.fromkeys(range(4))
        fitted = copy.deepcopy(self.net)
        train_hf(0, self.args, fitted, self.dataset, .1, vectors)
        torch.testing.assert_close(flat(fitted.parameters()), self.theta - .1 * self.gradient(range(4)))
        state, _, _, _ = retrain(0, self.args, self.net, self.dataset, .1, [1, 3])
        total, released = apply_deletions(fitted, vectors, [1, 3], online=True)
        torch.testing.assert_close(flat(total.values()), .025 * (self.gradient([1]) + self.gradient([3])))
        torch.testing.assert_close(released.state_dict(), state)
        torch.testing.assert_close(flat(released.parameters()), self.theta - .05 * self.gradient([0, 2]))

    def test_empty_batches_advance_decay_without_updates(self):
        _, loss, lr, steps = retrain(0, self.args, self.net, self.dataset, .1, range(4))
        self.assertEqual(steps, 2)
        self.assertEqual(loss.item(), 0.)
        self.assertAlmostEqual(lr, .1 * .8**2)
        torch.testing.assert_close(flat(self.net.parameters()), self.theta)

    def test_sequential_noise_is_not_fed_back_and_batch_keeps_all_ids(self):
        vectors = {i: [torch.full_like(p, .01) for p in self.net.parameters()] for i in range(51)}
        ids = list(vectors)
        clean = copy.deepcopy(self.net)
        _, released = apply_deletions(clean, vectors, ids, online=True, sigma=.1)
        total, batch = apply_deletions(self.net, vectors, ids, online=False)
        torch.testing.assert_close(flat(clean.parameters()), self.theta + .51)
        torch.testing.assert_close(flat(batch.parameters()), self.theta + flat(total.values()))
        torch.testing.assert_close(flat(clean.parameters()), flat(batch.parameters()))
        self.assertFalse(torch.allclose(flat(released.parameters()), flat(clean.parameters())))

    def test_release_mode_requires_explicit_scale(self):
        cfg = SimpleNamespace(application=True, std=.01, noise_l2_rms=None, sensitivity=None)
        self.assertEqual(release_std(cfg, self.net), .01)
        cfg.std = 0.
        with self.assertRaises(ValueError):
            release_std(cfg, self.net)
        cfg.noise_l2_rms = 1.
        self.assertAlmostEqual(release_std(cfg, self.net), 6**-.5)
        cfg.noise_l2_rms, cfg.sensitivity, cfg.epsilon, cfg.delta = None, 1., 1., 1e-5
        self.assertAlmostEqual(release_std(cfg, self.net), 3.730632, places=5)
        cfg.application = False
        self.assertEqual(release_std(cfg, self.net), 0.)

    def test_active_clip_uses_same_multiplier_as_training(self):
        self.args.clip = .02
        vectors = {1: None}
        loss = step_vectors(self.net, self.x, self.y, range(4), .2, self.args, vectors)
        loss.backward()
        norm = torch.nn.utils.clip_grad_norm_(self.net.parameters(), self.args.clip)
        self.assertGreater(norm, self.args.clip)
        effective_lr = .2 * self.args.clip / (norm + 1e-6)
        torch.testing.assert_close(flat(vectors[1]), effective_lr / 4 * self.gradient([1]))

    def test_selected_loss_order_and_accuracy_denominator(self):
        self.args.bs = 2
        ids = [3, 0, 2]
        acc, losses = evaluate_images(self.net, self.dataset, self.args, ids)
        logits = self.net(self.x[ids])
        expected = F.cross_entropy(logits, self.y[ids], reduction="none")
        torch.testing.assert_close(torch.tensor(losses, dtype=expected.dtype), expected)
        self.assertAlmostEqual(acc, 100 * (logits.argmax(1) == self.y[ids]).sum().item() / len(ids))

    def test_parameter_distance_excludes_batchnorm_buffers(self):
        reference = nn.BatchNorm1d(2).state_dict()
        current = copy.deepcopy(reference)
        current["weight"][0] += 3
        current["bias"][1] -= 4
        current["running_mean"].fill_(100)
        current["running_var"].zero_()
        current["num_batches_tracked"].fill_(50)
        self.assertEqual(parameter_distance(current, reference), 5.)

    def test_membership_ids_and_labels_are_aligned(self):
        ids = torch.arange(60_000)
        data = TensorDataset(ids, ids % 10)
        members = reduce_dataset_size(data, 1000, 42)
        tensor_members = Subset(data, torch.tensor(members.indices))
        others = get_non_overlapping_subsets(data, tensor_members, 59_000, 42)
        self.assertFalse(set(members.indices).intersection(others.indices))
        self.assertEqual(len(set(members.indices + others.indices)), 60_000)
        queried = ConcatDataset([Subset(tensor_members, [6, 4, 2]), Subset(others, [13, 0])])
        torch.testing.assert_close(ordered_targets(queried), torch.tensor([y for _, y in queried]))


if __name__ == "__main__":
    unittest.main()
