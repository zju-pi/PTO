"""FLUX.1-dev adapter. The training path uses the shifted Euler grid."""

from pathlib import Path

import torch


def schedule(steps, shift):
    t = torch.linspace(1, 0, steps + 1)
    return shift * t / (1 + (shift - 1) * t)


def advance(model, x, condition, grid, t, guide):
    hidden, pooled, txt_ids = condition
    b = x.shape[0]
    side = round(x.size(1) ** 0.5)
    if side * side != x.size(1):
        raise ValueError("Expected packed square latents")
    ids = x.new_zeros((side, side, 3))
    axis = torch.arange(side, device=x.device)
    ids[:, :, 1] = axis[:, None]
    ids[:, :, 2] = axis[None, :]
    time = torch.full((b,), float(grid[t]), device=x.device)
    velocity = model(
        hidden_states=x,
        encoder_hidden_states=hidden.expand(b, -1, -1),
        pooled_projections=pooled.expand(b, -1),
        timestep=time,
        guidance=torch.full_like(time, guide),
        txt_ids=txt_ids,
        img_ids=ids.reshape(-1, 3),
        return_dict=False,
    )[0]
    return x.float() + float(grid[t + 1] - grid[t]) * velocity.float()


def unpack(x):
    b, n, c = x.shape
    h = round(n**0.5)
    return (
        x.reshape(b, h, h, c // 4, 2, 2)
        .permute(0, 3, 1, 4, 2, 5)
        .reshape(b, c // 4, h * 2, h * 2)
    )


def make_scorer(directory, device):
    from hpsv2.src.open_clip import create_model_and_transforms, get_tokenizer

    root = Path(directory)
    model, _, transform = create_model_and_transforms(
        "ViT-H-14",
        str(root / "open_clip_pytorch_model.bin"),
        precision="amp",
        device=device,
        output_dict=True,
        with_score_predictor=False,
        with_region_predictor=False,
    )
    weights = torch.load(
        root / "HPS_v2.1_compressed.pt", map_location="cpu", weights_only=True
    )
    model.load_state_dict(weights["state_dict"])
    model.requires_grad_(False).eval()
    tokenizer = get_tokenizer("ViT-H-14")

    @torch.no_grad()
    def score(image, prompt):
        with torch.autocast("cuda", dtype=torch.float16):
            v = model(transform(image)[None].to(device), tokenizer([prompt]).to(device))
            return (v["image_features"] @ v["text_features"].T).float().reshape(1)

    return score


def prompts(path):
    lines = Path(path).read_text(encoding="utf8").splitlines()
    if not lines or any(not s.strip() for s in lines):
        raise ValueError("Use one nonempty prompt per line")
    return lines
