"""One prompt group. Indices into states follow rollout order, starting at noise."""

import math

import torch


def noise(shape, group, alpha, device, rng):
    """Eq. 6. The shared and independent components have unit variance."""
    if not 0 <= alpha <= 1:
        raise ValueError("alpha must lie in [0, 1]")
    base = torch.randn((1, *shape), device=device, generator=rng)
    delta = torch.randn((group, *shape), device=device, generator=rng)
    return math.sqrt(1 - alpha**2) * base + alpha * delta


def advantages(rewards):
    """[group, rewards]. Standardize each reward separately before averaging."""
    r = rewards.detach().float()
    if r.ndim != 2 or len(r) < 2 or r.size(1) == 0 or not torch.isfinite(r).all():
        raise ValueError("Expected finite scores of shape [group, rewards]")
    # Avoid roundoff in the mean of a constant FP32 reward column.
    centered = torch.where(r.amax(0) == r.amin(0), 0.0, r - r.mean(0))
    return (centered / (r.std(0) + 1e-8)).mean(1)


def partition(a, count):
    """Eq. 7. Rank for selection, then restore the original sampling order."""
    if not 0 < count < len(a) or count % 2:
        raise ValueError("Select a positive even number smaller than the group")
    start = len(a) // 2 - count // 2
    order = a.argsort(stable=True)
    primary = order[start : start + count].sort().values
    refs = torch.cat([order[:start], order[start + count :]])
    return primary.chunk(2), refs


def pair_loss(current, old, refs, weights, clip):
    """Eqs. 9–11 for one primary and step. Only current receives gradients."""
    if clip is None or not 0 < clip < 1:
        raise ValueError("PTO requires a positive clipping radius below one")
    if weights.shape != (len(refs),):
        raise ValueError("Expected a single advantage per reference trajectory")
    with torch.autocast(device_type=current.device.type, enabled=False):
        z = refs.detach().float().flatten(1)
        a = weights.detach().float()
        before = (z - old.detach().float().reshape(1, -1)).square().mean(1)
        after = (z - current.float().reshape(1, -1)).square().mean(1)
        valid = before > 1e-8
        ratio = (before[valid] - after[valid]).exp()
        a = a[valid]
        objective = a * ratio
        bound = a * ratio.clamp(1 - clip, 1 + clip)
        active = objective > bound
        objective = torch.minimum(objective, bound)
        # An empty slice keeps the graph connected for distributed training.
        return -objective.sum() / max(1, len(a)), active.sum(), len(a)


def iteration(predict, score, initial, optimizer, config, rng, clip_norm):
    """Algorithm 1. predict(x, step) advances a batch by one deterministic step."""
    if len(initial) != config["group"] or 3 * config["primaries"] != len(initial):
        raise ValueError("Select the middle third of the configured group")
    n = config["steps"]
    k = int((n - 1) * config["fraction"])
    if not 1 <= k < n:
        raise ValueError("Invalid transition fraction")
    with torch.no_grad():
        states = [initial.detach()]
        for t in range(n):
            states.append(predict(states[-1], t).detach())
        rewards = score(states[-1])
        if len(rewards) != len(initial):
            raise ValueError("Expected one row of rewards per trajectory")
        a = advantages(rewards)
        blocks, refs = partition(a, config["primaries"])
        # The terminal transition has no chance of being drawn.
        selected = {
            i: torch.randperm(n - 1, device=initial.device, generator=rng)[:k].tolist()
            for b in blocks
            for i in b.tolist()
        }
    stats = []
    for block in blocks:
        optimizer.zero_grad(set_to_none=True)
        total = initial.new_zeros((), dtype=torch.float32)
        active = total.clone()
        pairs = 0
        for i in block.tolist():
            for t in selected[i]:
                y = predict(states[t][i : i + 1], t)
                old = states[t + 1]
                loss, hit, num = pair_loss(
                    y, old[i], old[refs], a[refs], config["clip"]
                )
                loss = loss / (len(block) * k)
                loss.backward()
                total += loss.detach()
                active += hit
                pairs += num
        norm = clip_norm(config["max_grad_norm"])
        if not torch.isfinite(norm) or not torch.isfinite(total):
            raise FloatingPointError("Non-finite gradient or objective")
        optimizer.step()
        stats.append(
            torch.stack([total, active, total.new_tensor(pairs), norm.float()])
        )
    return rewards.detach().float().mean(0), torch.stack(stats)
