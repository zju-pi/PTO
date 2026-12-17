import unittest
from importlib.util import find_spec

import torch

from pto.flux import advance, schedule, unpack
from pto.objective import advantages, noise, pair_loss, partition
from pto.smoke import main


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
        main()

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
