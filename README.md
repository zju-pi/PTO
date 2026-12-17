# Pairwise Trajectory Optimization (PTO)

Reference code for **Aligning Flow Models with Pairwise Trajectory Optimization**.

PTO samples several deterministic trajectories for a prompt from correlated
Gaussian noise. The middle-ranked trajectories serve as primaries. Each
remaining trajectory supplies a reference state and the advantage of its own
final image. At selected denoising steps, PTO rewards movement toward references
with positive advantage and away from those with negative advantage.

![PTO rollout, trajectory selection and pairwise objective](assets/overview.png)

This repository provides a reference implementation of the PTO objective
and the single-reward FLUX.1-dev training and evaluation pipeline with HPS-v2.1.
The four-GPU reimplementation has not been validated end to end against the
paper results. The original prompt splits and trained checkpoints are not included.

## Qualitative results

![FLUX.1-dev and six alignment runs on five shared prompts](assets/comparison.jpg)

All columns use the same prompts. A dagger (†) marks checkpoints released
by the original authors.

## Quick start

Use Python 3.11 to run the CPU tests without downloading model weights.

~~~bash
git clone https://github.com/zju-pi/PTO.git
cd PTO
python -m pip install -e .
python -m unittest discover -s tests -v
~~~

The tests cover the clipped loss and its gradient, primary selection and
both optimizer updates. Installing Diffusers enables the tiny FLUX test.

## Prepare a FLUX run

On Linux with CUDA and four BF16-capable GPUs, install a matching CUDA build
of PyTorch 2.6.0 and torchvision 0.21.0, then run:

~~~bash
python -m pip install -e '.[flux]'
python -m pip check
~~~

Supply local copies of the following resources under their respective terms.
Only load weights from trusted sources.

| Path | Contents |
|---|---|
| weights/flux/ | [FLUX.1-dev](https://huggingface.co/black-forest-labs/FLUX.1-dev) Diffusers directory, including model_index.json, transformer, VAE, text encoders, tokenizers and scheduler |
| weights/hps/open_clip_pytorch_model.bin | [ViT-H-14](https://huggingface.co/laion/CLIP-ViT-H-14-laion2B-s32B-b79K) |
| weights/hps/HPS_v2.1_compressed.pt | [HPS-v2.1](https://huggingface.co/xswu/HPSv2) |
| data/train.txt and data/test.txt | HPDv2 prompts, one UTF-8 prompt per line, in fixed order. See [HPSv2](https://github.com/tgxs002/HPSv2). |

The main experiment uses 1,200 training and 1,000 held-out prompts. The check below rejects empty lines, repeated prompts
and exact train/test overlaps, and prints ordered split fingerprints.

~~~bash
python -m pto.check_data data/train.txt data/test.txt
~~~

## Train and evaluate

First check one iteration with a fresh output directory:

~~~bash
torchrun --standalone --nproc-per-node=4 -m pto.train \
  --model weights/flux --hps weights/hps --prompts data/train.txt \
  --config configs/flux_hps.json --iterations 1 --output outputs/pilot
~~~

For the 300-iteration configuration, omit the pilot override:

~~~bash
torchrun --standalone --nproc-per-node=4 -m pto.train \
  --model weights/flux --hps weights/hps --prompts data/train.txt \
  --config configs/flux_hps.json --output outputs/main
~~~

The trainer saves config.json and logs each iteration to metrics.jsonl.
It saves full transformer weights every 100 iterations and at the end. Allow about 48 GB per FP32 checkpoint
and enough host RAM for model loading and state gathering. Checkpoints are
for evaluation only. Use a new output directory for each run.

~~~bash
python -m pto.evaluate --model weights/flux --hps weights/hps \
  --prompts data/test.txt --seed 42 --steps 8 --output outputs/base
python -m pto.evaluate --model weights/flux --hps weights/hps \
  --prompts data/test.txt --seed 42 --steps 8 --output outputs/pto \
  --checkpoint outputs/main/iteration-300.safetensors
~~~

Each command writes scores.jsonl and summary.json. The evaluator pairs
images by prompt order and seed. Add --save-images to keep the PNGs.

## Training details

The [FLUX configuration](configs/flux_hps.json) uses four GPUs, each handling
one prompt per iteration. For each prompt, PTO samples 12 trajectories with
an initial noise perturbation scale of 0.3 and scores the final images with
HPS-v2.1. It selects ranks 5–8 by reward, restores their sampling order and
splits them into two pairs of primaries, one per optimizer step. Both updates
use the same eight references.

For each primary, PTO samples four of the first seven transitions without
replacement. The [objective](pto/objective.py) compares the current prediction
`y` and the original rollout state `x` against the same reference state `z`.
With mean squared distance `D` and reference advantage `A_j`, each pair contributes

~~~text
r = exp(D(x,z) - D(y,z))
loss = -min(A_j * r, A_j * clamp(r, 1 - epsilon, 1 + epsilon))
~~~

Only `y` receives gradients. Distances and ratios use FP32. The implementation
excludes pairs with `D(x,z) <= 1e-8` and sets the loss to zero for an empty
reference set. With `epsilon = 0.0001`, `active_pairs` counts pairs where
clipping changes the objective.

The [trainer](pto/train.py) uses FSDP and an eight-step shifted Euler schedule
(shift 3, guidance 3.5) at 720 × 720. The 300 iterations yield 600 optimizer
steps. The [evaluator](pto/evaluate.py) uses the local Diffusers scheduler
at 1024 × 1024 with guidance 3.5. Use `--steps 6` or `--steps 16` to vary
the inference budget.

<details>
<summary>Multi-reward settings from the paper</summary>

The executable trainer covers FLUX with HPS-v2.1 only. In the joint-reward
experiments, we standardize HPS-v2.1, PickScore and ImageReward separately
within each prompt group and average the three advantages.

| PTO setting | SD3.5-Medium | Z-Image-Turbo |
|---|---|---|
| Training resolution | 512 x 512 | 1024 x 1024 |
| Iterations / prompts per iteration | 40 / 48 | 50 / 48 |
| Trajectories / primaries / primaries per update | 24 / 8 / 4 | 12 / 4 / 2 |
| Training sampler / guidance | 25 DPM-Solver++ (2M) steps, flow shift 3 / 1.0 | 9 Euler steps / off |
| Selected transitions per primary | First 24, retaining solver history | Four of the first eight |
| Evaluation | EMA, 40 Euler steps, guidance 4.5 | Final weights, 9 steps, guidance off |

Both use LoRA rank 32 with scaling parameter 64, learning rate 0.0003,
noise perturbation 0.3 and clipping radius 0.0001.

</details>

## Attribution and terms

The implementation draws on [DanceGRPO](https://github.com/XueZeyue/DanceGRPO)
and [FastVideo](https://github.com/hao-ai-lab/FastVideo). It uses Diffusers
and HPSv2. See [NOTICE](NOTICE) for third-party attribution. The new code is provided
without a public license. Data and model weights are
distributed separately by their providers.
