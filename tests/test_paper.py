"""Independent checks against the equations and schedules in the paper."""

import json
import tempfile
import unittest
from pathlib import Path

import torch

from pto.objective import advantages, iteration, pair_loss, partition
from pto.train import load_config


class PaperTests(unittest.TestCase):
    def test_config(self):
        config = load_config(
            Path(__file__).resolve().parents[1] / "configs/flux_hps.json"
        )
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "config.json"
            for invalid in [dict(clip=None), dict(primaries=6), dict(unknown=True)]:
                path.write_text(json.dumps({**config, **invalid}))
                with self.assertRaises(ValueError):
                    load_config(path)

    def test_constant_and_joint_rewards(self):
        scores = torch.tensor([[0.31, 4.0, 3.0], [0.31, 3.0, 1.0], [0.31, 5.0, 2.0]])
        torch.testing.assert_close(
            advantages(scores), torch.tensor([1.0, -2.0, 1.0]) / 3
        )
        same = torch.full((12, 1), 0.3312)
        self.assertTrue(advantages(same).eq(0).all())

    def test_primary_blocks(self):
        for g in [12, 24]:
            a = torch.randperm(g, generator=torch.Generator().manual_seed(6))
            blocks, refs = partition(a, g // 3)
            selected = torch.cat(blocks)
            self.assertEqual([len(b) for b in blocks], [g // 6] * 2)
            torch.testing.assert_close(
                selected, torch.where((a >= g // 3) & (a < 2 * g // 3))[0]
            )
            self.assertEqual(len(refs), 2 * g // 3)

    def test_equation_11(self):
        old = torch.tensor([1.0, 2.0, 3.0])
        y = torch.tensor([1.1, 1.95, 3.0], requires_grad=True)
        z = torch.stack([old, old + 1, old - 1, old + 2, old - 2])
        a = torch.tensor([8.0, 1.0, 1.0, -2.0, -2.0])
        loss, hits, count = pair_loss(y, old, z, a, 1e-4)
        terms = []
        for j in range(1, 5):
            r = torch.exp(((old - z[j]).square().sum() - (y - z[j]).square().sum()) / 3)
            terms.append(torch.minimum(a[j] * r, a[j] * r.clamp(0.9999, 1.0001)))
        expected = -torch.stack(terms).mean()
        self.assertEqual((count, hits.item()), (4, 2))
        torch.testing.assert_close(loss, expected)
        torch.testing.assert_close(
            torch.autograd.grad(loss, y)[0], torch.autograd.grad(expected, y)[0]
        )

    def test_algorithm_one(self):
        cfg = json.loads(
            (Path(__file__).resolve().parents[1] / "configs/flux_hps.json").read_text()
        )
        self.assertEqual(
            (
                cfg["group"],
                cfg["steps"],
                cfg["primaries"],
                cfg["clip"],
                cfg["fraction"],
            ),
            (12, 8, 4, 1e-4, 0.6),
        )
        # Noise and rewards have deliberately different orders.
        x = torch.arange(12.0).reshape(-1, 1)
        ranks = torch.tensor([1, 7, 2, 10, 8, 0, 5, 3, 6, 11, 4, 9])
        w = torch.nn.Parameter(torch.tensor(0.0))
        opt = torch.optim.SGD([w], lr=0.0001)
        calls = []

        def predict(state, t):
            if torch.is_grad_enabled():
                calls.append((int(state.item()), t, w.item()))
            return state + w

        def score(final):
            torch.testing.assert_close(final, x)
            return ranks.float()[:, None]

        _, stats = iteration(
            predict,
            score,
            x,
            opt,
            cfg,
            torch.Generator().manual_seed(1),
            lambda limit: torch.nn.utils.clip_grad_norm_([w], limit),
        )
        self.assertEqual(len(calls), 16)
        self.assertEqual(stats[:, 2].tolist(), [64, 64])
        for block, i in enumerate([1, 6, 8, 10]):
            batch = calls[4 * block : 4 * block + 4]
            self.assertEqual({j for j, _, _ in batch}, {i})
            steps = {t for _, t, _ in batch}
            self.assertTrue(len(steps) == 4 and steps <= set(range(7)))
        self.assertEqual({v for _, _, v in calls[:8]}, {0.0})
        self.assertNotEqual(calls[8][2], 0.0)
