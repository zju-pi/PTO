"""Offline CPU exercise of the same two-update loop used by the FLUX trainer."""

import torch

from .objective import iteration, noise


def main():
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
    reward, stats = iteration(
        predict,
        score,
        noise((8,), 12, 0.3, "cpu", rng),
        opt,
        config,
        rng,
        lambda limit: torch.nn.utils.clip_grad_norm_(model.parameters(), limit),
    )
    assert stats[:, 2].tolist() == [64, 64] and stats[0, 1] == 0
    assert opt.state[model.weight]["step"] == 2 and not torch.equal(model.weight, start)
    print(
        "Synthetic reward",
        reward.item(),
        "active pairs per update",
        stats[:, 1].tolist(),
    )


if __name__ == "__main__":
    main()
