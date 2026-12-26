# depthvlm-alt-h200

Run package (one GPU per job): **where should geometric information enter a vision-language model?**
Three ways of adding the same amount of trainable capacity to **DepthVLM-4B** are trained with identical data, image
order, losses, depth head, schedule and initial values. Only the place where the LoRA acts, and whether the patch
tokens may attend to the added tokens, differs:

| `ARMS` | LoRA (rank 64, 24 blocks, 25.17 M) acts on | patches see the added tokens | geometry maps for the depth head |
|---|---|---|---|
| `enc`  | the image encoder's patch tokens (the encoder itself is adapted) | – | adapted patch features of blocks 5 / 11 / 17 / 23 |
| `open` | about 600 added query tokens | yes (no attention mask) | the token features of the same blocks |
| `tok`  | about 600 added query tokens | no (read-only tokens, the proposed method) | the token features of the same blocks |

Common to all three: 373,899 images (124,633 labelled + 249,266 pseudo-labelled), 93,474 optimizer steps
(batch 1 x accumulation 4), a 47.15 M DPT-style relative-depth head, the same loss, one pre-chosen checkpoint (the last
one). `enc` and `open` change the features that the language model receives, so gradients also flow through the frozen
language model; `tok` leaves every original computation untouched.

The proposed method (`tok`) is trained once more here, on the same hardware as the two alternatives, so that the
comparison does not mix machines. The LoRA learning rate is tuned for the two alternatives only (three values on the
first 20,000 images, chosen on 700 validation images); `tok` keeps its original value.

## Usage

```bash
bash run.sh check [DATA_REPO=<account>/<repo> DATA_TOKEN=<read-only token>]    # 1-2 min, installs nothing
bash run.sh smoke DATA_REPO=... DATA_TOKEN=...      # about 1 h: code checks, first 200 steps of every arm, resume, memory, speed
bash run.sh lr    DATA_REPO=... DATA_TOKEN=...      # LoRA learning rate of `enc` and `open` (3e-5, 1e-4, 3e-4; one more step outwards if an edge value wins)
bash run.sh run   ARMS=enc  LR_ENC=<value>  DATA_REPO=... DATA_TOKEN=...       # full training of one arm (or several: ARMS=enc,open,tok PAR=2)
bash run.sh run   ARMS=open LR_OPEN=<value> DATA_REPO=... DATA_TOKEN=...
bash run.sh run   ARMS=tok  DATA_REPO=... DATA_TOKEN=...
```

`run.sh` documents every `KEY=value` argument at the top. Tables are printed at the end of the console output; logs,
validation scores and trained weights are packed into `results.zip`. The six evaluation sets and the VLM benchmarks are
**not** used here: the trained weights are scored afterwards, for all three arms, on one local GPU with one code path.

`smoke` stops with an error unless
1. all three arms, attached but switched off, reproduce the original model bit for bit,
2. the first 200 steps of `tok` reproduce the recorded log of the original run within 1 %,
3. the three arms start from identical head / LoRA values, and a run resumed from a checkpoint matches an uninterrupted one.

## Decision rule (fixed before any run)

`d` = alternative − `tok` (both trained here), mean SILog over six evaluation sets, paired per image, 95 % scene-cluster
bootstrap.

- "Different" requires |d| >= 0.30, an interval that excludes 0, and the same sign both against the original run of `tok`
  and with DIODE left out (DIODE is 45 % of the six-set sum but has only ten scene clusters).
- Otherwise the arms are "not separable". `tok` is then called "within 0.30" only if the whole interval of `d` lies above
  -0.30; if it does not, nothing is said about accuracy.
- |d| between 0.20 and 0.50 stays provisional until the arm has been trained a second time.
- Text answers count as "unchanged" only if every answer is identical.

## What is and is not in this repository

- **Not included:** training data. The packs live in a private store and are fetched at run time (`setup/get_data.py`;
  `setup/data.json` lists file names, sizes and checksums only). Several source datasets do not allow redistribution.
- **Not included:** model weights. `setup/get_weights.py` downloads the public DepthVLM-4B checkpoint at a pinned
  revision and verifies sizes and hashes (`setup/weights.json`). See the model card for its license and citation.
- `setup/fetch_code.sh` downloads pinned commits of the evaluation code and of the upstream DepthVLM code and verifies
  them against `setup/code.sha256`.

## Layout

- `run.sh` — entry point (stall detection, retries, result packing; same runner as the earlier H200 packages).
- `envs/train.txt` — pinned environment.
- `src/scale_keep/sk_alt.py` — training entry; `sk_alt_model.py` — the three arms; `sk_alt_check.py` — code checks and
  the smoke table; `sk_alt_jobs.py` — several trainings on one GPU, retries, periodic copies of the resumable checkpoint,
  and the weights and logs of every finished training copied to the result folder as soon as it ends.
- `src/coarse_branch/cb6_one_stage.py` — the original training function, used unchanged by all three arms.

Code comments are in Korean.
