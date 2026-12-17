# Reproduction notes

## What the code computes

For each prompt, the training sampler draws 12 noise tensors with a shared
Gaussian component and independent perturbations of scale 0.3. All 12
trajectories use the same eight-step shifted Euler schedule. HPS-v2.1
scores the decoded final images. The group advantage subtracts the mean and
divides by the sample standard deviation plus 1e-8. A constant reward gives
zero advantage.

Select ranks 5 through 8 in ascending advantage order, then restore their
original sample order. Split these four primaries into two blocks for two
optimizer updates. Both blocks use the same cached rollout and the same
eight reference trajectories. For each primary, sample four of the first
seven transitions without replacement. The terminal transition is excluded.

For a cached primary state x, its current prediction y and a reference z,
let D be the mean squared distance over latent coordinates.

~~~text
r = exp(D(x,z) - D(y,z))
loss = -min(A_j * r, A_j * clamp(r, 1 - epsilon, 1 + epsilon))
~~~

Only y receives gradients. The reference advantage A_j is constant along
its trajectory. Distances and ratios are computed in FP32. References with
D(x,z) <= 1e-8 are omitted. An empty comparison contributes zero. The loss
averages over valid references, selected steps and primaries within a block.
With epsilon = 0.0001, active_pairs counts pairs for which clipping strictly
changes the objective. It does not count every ratio outside the interval.

## Budget and outputs

Each of four workers handles one prompt per iteration. An iteration scores
48 images and recomputes 64 primary transitions with gradients across the
workers. Each prediction is compared with up to eight references. Without
degenerate pairs this gives 256 comparisons per optimizer update across all
workers. The full schedule has 600 optimizer updates. Training resolution
is 720 x 720. Evaluation uses 1024 x 1024, guidance 3.5 and the local
Diffusers inference scheduler. Use --steps 6 or --steps 16 for other budgets.

## Joint reward settings in Appendix A

The following settings describe the paper. Only the group advantage and
primary partition functions are shared with these experiments in this package.
The executable trainer targets the single-reward FLUX run.

| PTO setting | SD3.5-Medium | Z-Image-Turbo |
|---|---|---|
| Training resolution | 512 x 512 | 1024 x 1024 |
| Iterations / prompts per iteration | 40 / 48 | 50 / 48 |
| Trajectories / primaries / primaries per update | 24 / 8 / 4 | 12 / 4 / 2 |
| Training sampler / guidance | 25 DPM-Solver++ (2M) steps, flow shift 3 / 1.0 | 9 Euler steps / off |
| Selected transitions per primary | First 24, retaining solver history | Four of the first eight |
| Evaluation | EMA, 40 Euler steps, guidance 4.5 | Final weights, 9 steps, guidance off |

Both use LoRA rank 32 with scaling parameter 64, learning rate 0.0003,
noise perturbation 0.3 and clipping radius 0.0001. Joint training on all
three backbones standardizes HPS-v2.1, PickScore and ImageReward individually
within each prompt group before averaging their advantages.

## Scope and validation

The paper fixes the group size, optimizer schedule and training resolution.
The FLUX adapter uses a shifted Euler grid (shift 3) with guidance 3.5.
The grid supplies both the model noise level and the Euler step size without
rounding. The choice of seed 42 for noise, checkpoint interval, activation
checkpointing and CPU text encoding are implementation settings. The paper
specifies sampler seed 1223627 independently of the noise seed. The evaluator
uses a 1024-pixel square canvas and guidance 3.5 as in the released-checkpoint
comparison. The full four-GPU run and paper metrics have not been reproduced
with this release.

The trainer implements single-reward FLUX training. The advantage function
also accepts multiple reward columns, but the other reward models, SD3.5,
Z-Image, competing methods, original split files and published checkpoints
are outside this release. Matching dataset sizes alone does not establish
a matched evaluation.

For a pilot, inspect both updates in metrics.jsonl and check that the loss
and gradient norms are finite. Compare base and trained scores only with
the same prompt hashes, seeds and inference settings. Record the environment,
device model, model revisions, split fingerprints and elapsed time.
