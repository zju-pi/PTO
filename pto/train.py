"""One local prompt group per process. Run with torchrun."""

import argparse
import json
from functools import partial
from pathlib import Path

import torch
import torch.distributed as dist

from .flux import advance, make_scorer, prompts, schedule, unpack
from .objective import iteration, noise


def load_config(path):
    """Reject unrecognized options instead of silently ignoring them."""
    config = json.loads(Path(path).read_text())
    required = set(
        "seed sampler_seed iterations save_every world_size resolution steps shift guidance group primaries alpha fraction clip lr weight_decay max_grad_norm".split()
    )
    if set(config) != required:
        raise ValueError(
            f"Unexpected or missing FLUX fields: {sorted(set(config) ^ required)}"
        )
    if not (
        config["group"] == 3 * config["primaries"]
        and config["primaries"] > 0
        and config["primaries"] % 2 == 0
    ):
        raise ValueError("Expected an even middle third for two updates")
    if config["clip"] is None or not 0 < config["clip"] < 1:
        raise ValueError("A positive clipping radius below one is required")
    return config


def save(net, output, step):
    from safetensors.torch import save_file
    from torch.distributed.fsdp import (
        FullStateDictConfig,
        StateDictType,
    )
    from torch.distributed.fsdp import (
        FullyShardedDataParallel as FSDP,
    )

    with FSDP.state_dict_type(
        net,
        StateDictType.FULL_STATE_DICT,
        FullStateDictConfig(offload_to_cpu=True, rank0_only=True),
    ):
        weights = net.state_dict()
        if dist.get_rank() == 0:
            file = output / f"iteration-{step}.safetensors"
            save_file(weights, str(file.with_suffix(".tmp")))
            file.with_suffix(".tmp").replace(file)
    dist.barrier()


def train(args):
    from diffusers import FluxPipeline, FluxTransformer2DModel
    from diffusers.image_processor import VaeImageProcessor
    from torch.distributed.fsdp import FullyShardedDataParallel as FSDP
    from torch.distributed.fsdp import MixedPrecision
    from torch.distributed.fsdp.wrap import transformer_auto_wrap_policy

    c = load_config(args.config)
    rank = dist.get_rank()
    world = dist.get_world_size()
    device = torch.device("cuda", torch.cuda.current_device())
    n = c["iterations"] if args.iterations is None else args.iterations
    data = prompts(args.prompts)
    if world != c["world_size"] or len(data) < world * n or n < 1:
        raise ValueError(
            "Use the configured world size and at least one prompt per rank per iteration"
        )
    out = Path(args.output)
    if rank == 0:
        out.mkdir(parents=True, exist_ok=False)
        (out / "config.json").write_text(json.dumps(dict(c, iterations=n), indent=2))
    dist.barrier()
    torch.manual_seed(c["seed"])
    order = torch.randperm(
        len(data), generator=torch.Generator().manual_seed(c["sampler_seed"])
    )
    rng = torch.Generator(device=device).manual_seed(c["seed"] + rank)
    pipe = FluxPipeline.from_pretrained(
        args.model, transformer=None, torch_dtype=torch.bfloat16, local_files_only=True
    )
    vae = pipe.vae.requires_grad_(False).eval().to(device)
    processor = VaeImageProcessor(vae_scale_factor=8)
    hps = make_scorer(args.hps, device)
    net = FluxTransformer2DModel.from_pretrained(
        args.model,
        subfolder="transformer",
        torch_dtype=torch.float32,
        local_files_only=True,
    )
    net.train()
    net.enable_gradient_checkpointing()
    layers = {type(net.transformer_blocks[0]), type(net.single_transformer_blocks[0])}
    net = FSDP(
        net,
        device_id=device,
        auto_wrap_policy=partial(
            transformer_auto_wrap_policy, transformer_layer_cls=layers
        ),
        mixed_precision=MixedPrecision(
            param_dtype=torch.bfloat16,
            reduce_dtype=torch.float32,
            buffer_dtype=torch.bfloat16,
        ),
    )
    opt = torch.optim.AdamW(
        net.parameters(), lr=c["lr"], weight_decay=c["weight_decay"], foreach=False
    )
    grid = schedule(c["steps"], c["shift"])
    for j in range(n):
        prompt = data[order[world * j + rank].item()]
        with torch.no_grad():
            # Keep both frozen text encoders on CPU throughout training.
            condition = tuple(
                x.to(device)
                for x in pipe.encode_prompt(
                    prompt=prompt, prompt_2=prompt, device=torch.device("cpu")
                )
            )

        def predict(x, t):
            with torch.autocast("cuda", dtype=torch.bfloat16):
                return torch.cat(
                    [
                        advance(net, b, condition, grid, t, c["guidance"])
                        for b in x.split(4)
                    ]
                )

        def score(x):
            result = []
            for latent in unpack(x).split(1):
                z = latent / vae.config.scaling_factor + vae.config.shift_factor
                image = vae.decode(z.to(vae.dtype), return_dict=False)[0]
                result.append(hps(processor.postprocess(image)[0], prompt))
            return torch.stack(result)

        x = noise(
            ((c["resolution"] // 16) ** 2, 64), c["group"], c["alpha"], device, rng
        )
        reward, stats = iteration(predict, score, x, opt, c, rng, net.clip_grad_norm_)
        dist.all_reduce(reward)
        dist.all_reduce(stats)
        if rank == 0:
            event = {"iteration": j + 1, "hps": reward.item() / world, "updates": []}
            for loss, hits, count, norm in stats.tolist():
                event["updates"].append(
                    dict(
                        loss=loss / world,
                        valid_pairs=int(count),
                        active_pairs=int(hits),
                        grad_norm=norm / world,
                    )
                )
            with (out / "metrics.jsonl").open("a") as f:
                print(json.dumps(event), file=f)
            print(event, flush=True)
        if (j + 1) % c["save_every"] == 0 or j + 1 == n:
            save(net, out, j + 1)


def main():
    import os

    p = argparse.ArgumentParser(description=__doc__)
    for name in ["model", "hps", "prompts", "output"]:
        p.add_argument("--" + name, required=True)
    p.add_argument("--config", default="configs/flux_hps.json")
    p.add_argument("--iterations", type=int)
    args = p.parse_args()
    torch.cuda.set_device(int(os.environ["LOCAL_RANK"]))
    dist.init_process_group("nccl")
    try:
        train(args)
    finally:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
