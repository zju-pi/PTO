# Pairwise Trajectory Optimization (PTO)

Reference code for **Aligning Flow Models with Pairwise Trajectory Optimization**.

PTO samples several deterministic trajectories for a prompt from correlated
Gaussian noise. The middle-ranked trajectories serve as primaries. Each
remaining trajectory supplies a reference state and the advantage of its own
final image. At selected denoising steps, PTO rewards movement toward references
with positive advantage and away from those with negative advantage.

This release covers the core objective and a FLUX.1-dev / HPS-v2.1 training
and evaluation path. It is a reimplementation. The GPU pipeline has not yet
been validated end to end. See [reproduction notes](docs/reproduction.md)
for differences from the original runs and the scope of the tests.

## Run a small example

From the root directory in a clean Python 3.11 environment:

~~~bash
python -m pip install -e .
python -m pto.smoke
python -m unittest discover -s tests -v
~~~

The example uses a small linear model and synthetic rewards on CPU. It
checks that an iteration makes two optimizer updates and evaluates 64 valid
pairs per update. These are software checks, not scores from the paper.
The tiny FLUX test runs when Diffusers is installed. No weights are required
for these checks.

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

The main experiment uses 1,200 training and 1,000 held-out prompts. The exact
split is not included. The check below rejects empty lines, repeated prompts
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

## Code guide

| File | Purpose |
|---|---|
| [objective.py](pto/objective.py) | Noise, advantages, selection, clipped pair loss and two-update loop |
| [flux.py](pto/flux.py) | Shifted Euler steps, packed latents, HPS scoring |
| [train.py](pto/train.py) | Distributed transformer fine-tuning with PyTorch FSDP |
| [evaluate.py](pto/evaluate.py) | Paired-seed generation and HPS-v2.1 evaluation |
| [test_paper.py](tests/test_paper.py) | Equation (11), gradient, primary blocks and Algorithm 1 |
| [test_pto.py](tests/test_pto.py) | CPU tests for the objective and model adapter |

## Attribution and terms

The implementation draws on [DanceGRPO](https://github.com/XueZeyue/DanceGRPO)
and [FastVideo](https://github.com/hao-ai-lab/FastVideo). It uses Diffusers
and HPSv2. See [NOTICE](NOTICE) for third-party attribution. The new code is provided
without a public license. Data and model weights are
distributed separately by their providers.
