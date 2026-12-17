import json
import tempfile
import unittest
from importlib.util import find_spec
from pathlib import Path

import torch

from pto.flux import advance, schedule, unpack
from pto.objective import advantages, iteration, noise, pair_loss, partition
from pto.train import load_config


class TestObjective(unittest.TestCase):
    def test_order(self):
        a = torch.tensor([5, 1, 4, 2, 6, 3])
        blocks, refs = partition(a, 2)
        self.assertEqual([b.item() for b in blocks], [2, 5])
        self.assertEqual(sorted(refs.tolist()), [0, 1, 3, 4])

    def test_signed_gradient(self):
        y = torch.tensor([1.0, 2.0], requires_grad=True)
        old = y.detach().requires_grad_()
        z = torch.tensor([[0.0, 0.0], [2.0, 5.0]], requires_grad=True)
        a = torch.tensor([2.0, -1.0], requires_grad=True)
        loss, hits, count = pair_loss(y, old, z, a, 1e-4)
        self.assertEqual((loss.item(), hits.item(), count), (-0.5, 0, 2))
        loss.backward()
        torch.testing.assert_close(y.grad, ((y - z) * a[:, None]).mean(0))
        self.assertTrue(all(t.grad is None for t in [old, z, a]))

    def test_clip(self):
        for sign in [1.0, -1.0]:
            for x in [0.9, 1.1]:
                y = torch.tensor([x], requires_grad=True)
                loss, hits, _ = pair_loss(
                    y, torch.ones(1), torch.zeros(1, 1), torch.tensor([sign]), 1e-4
                )
                loss.backward()
                active = sign * (1 - x) > 0
                self.assertEqual(hits.item(), int(active))
                self.assertEqual(y.grad.item() == 0, active)

    def test_degenerate(self):
        y = torch.ones(3, requires_grad=True)
        loss, _, count = pair_loss(y, y, torch.ones(2, 3), torch.ones(2), 1e-4)
        loss.backward()
        self.assertEqual(count, 0)
        torch.testing.assert_close(y.grad, torch.zeros(3))
        a = advantages(torch.tensor([[1.0, 2.0], [1.0, 4.0], [1.0, 6.0]]))
        torch.testing.assert_close(a, torch.tensor([-0.5, 0.0, 0.5]))

    def test_noise(self):
        x = noise((50000,), 2, 0.3, "cpu", torch.Generator().manual_seed(14))
        self.assertAlmostEqual(x.var().item(), 1.0, delta=0.025)
        self.assertAlmostEqual((x[0] - x[1]).square().mean().item(), 0.18, delta=0.005)

    def test_iteration(self):
        torch.manual_seed(31)
        rng = torch.Generator().manual_seed(31)
        model = torch.nn.Linear(8, 8)
        opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
        start = model.weight.detach().clone()

        def predict(x, t):
            return x - model(x) / 8

        def score(x):
            return -((x - 1) ** 2).mean(1, keepdim=True)

        config = dict(
            group=12, steps=8, fraction=0.6, clip=1e-4, primaries=4, max_grad_norm=1.0
        )
        _, stats = iteration(
            predict,
            score,
            noise((8,), 12, 0.3, "cpu", rng),
            opt,
            config,
            rng,
            lambda limit: torch.nn.utils.clip_grad_norm_(model.parameters(), limit),
        )
        self.assertEqual(stats[:, 2].tolist(), [64, 64])
        self.assertEqual(stats[0, 1].item(), 0)
        self.assertEqual(opt.state[model.weight]["step"].item(), 2)
        self.assertFalse(torch.equal(model.weight, start))

    def test_adapter(self):
        x = torch.randn(2, 4, 64)
        self.assertEqual(unpack(x).shape, (2, 16, 4, 4))
        grid = schedule(8, 3.0)
        self.assertTrue(torch.all(grid[:-1] > grid[1:]))

        def velocity(**kw):
            torch.testing.assert_close(kw["timestep"], grid[i].expand(2))
            self.assertEqual(kw["img_ids"].shape, (4, 3))
            return (torch.ones_like(kw["hidden_states"]),)

        condition = (torch.randn(1, 3, 8), torch.randn(1, 8), torch.zeros(3, 3))
        y = x
        for i in range(8):
            y = advance(velocity, y, condition, grid, i, 3.5)
        torch.testing.assert_close(y, x - 1)

    @unittest.skipUnless(find_spec("diffusers"), "Optional Diffusers integration")
    def test_tiny_flux(self):
        from diffusers import FluxTransformer2DModel

        net = FluxTransformer2DModel(
            patch_size=1,
            in_channels=64,
            num_layers=1,
            num_single_layers=1,
            attention_head_dim=16,
            num_attention_heads=1,
            joint_attention_dim=8,
            pooled_projection_dim=8,
            guidance_embeds=True,
            axes_dims_rope=(4, 4, 8),
        )
        condition = (torch.randn(1, 3, 8), torch.randn(1, 8), torch.zeros(3, 3))
        y = advance(net, torch.randn(2, 4, 64), condition, schedule(8, 3.0), 0, 3.5)
        y.mean().backward()
        self.assertIsNotNone(net.proj_out.weight.grad)


class TestData(unittest.TestCase):
    def test_exclude_overlaps(self):
        from pto.check_data import check

        with self.assertRaises(ValueError):
            check(["a", "b"], ["b"])
        with self.assertRaises(ValueError):
            check(["a", "a"], ["c"])


class TestTrainingSchedule(unittest.TestCase):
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

    def test_clipped_loss_and_gradient(self):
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

    def test_two_update_schedule(self):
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
