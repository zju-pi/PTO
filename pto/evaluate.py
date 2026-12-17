"""Evaluate a local FLUX.1-dev transformer on one image per prompt."""

import argparse
import hashlib
import json
from pathlib import Path

import torch

from .flux import make_scorer, prompts


@torch.no_grad()
def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ["model", "hps", "prompts", "output"]:
        p.add_argument("--" + name, required=True)
    p.add_argument("--checkpoint", help="Omit for the base model")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--steps", type=int, default=8)
    p.add_argument("--save-images", action="store_true")
    args = p.parse_args()
    from diffusers import FluxPipeline
    from safetensors.torch import load_file

    lines = prompts(args.prompts)
    out = Path(args.output)
    out.mkdir(parents=True, exist_ok=False)
    pipe = FluxPipeline.from_pretrained(
        args.model, torch_dtype=torch.bfloat16, local_files_only=True
    )
    if args.checkpoint:
        pipe.transformer.load_state_dict(load_file(args.checkpoint), strict=True)
    pipe.enable_model_cpu_offload()
    score = make_scorer(args.hps, "cuda")
    total = 0.0
    with (out / "scores.jsonl").open("x") as f:
        for i, line in enumerate(lines):
            seed = args.seed + i
            image = pipe(
                line,
                height=1024,
                width=1024,
                guidance_scale=3.5,
                num_inference_steps=args.steps,
                generator=torch.Generator().manual_seed(seed),
            ).images[0]
            s = score(image, line).item()
            total += s
            if args.save_images:
                image.save(out / f"{i:05d}.png")
            print(
                json.dumps(
                    dict(
                        index=i,
                        prompt_hash=hashlib.sha256(line.encode()).hexdigest(),
                        seed=seed,
                        hps=s,
                    )
                ),
                file=f,
                flush=True,
            )
    result = dict(
        mean_hps=total / len(lines),
        count=len(lines),
        steps=args.steps,
        seed=args.seed,
        checkpoint=Path(args.checkpoint).name if args.checkpoint else "base",
    )
    (out / "summary.json").write_text(json.dumps(result, indent=2))
    print(result)


if __name__ == "__main__":
    main()
