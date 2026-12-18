<!--
SPDX-FileCopyrightText: 2026 Mian-Heng Shan
SPDX-License-Identifier: Apache-2.0
-->

<h1 align="center">[ICLR 2027] LiteCa: Memory-Efficient Feature Caching for Diffusion Acceleration</h1>

<p align="center">
  <a href="https://samynhn.github.io/">Mian-Heng Shan</a>·
  <a href="https://cdfan0627.github.io/">Cheng-De Fan</a><sup>*</sup> ·
  Cheng-Yu Yang<sup>*</sup><br>
  <a href="https://scholar.google.com/citations?user=hDmmBGwAAAAJ">Cheng-Kuan Lin</a>·
  <a href="https://scholar.google.com/citations?user=BvZeOPIAAAAJ">Yu-Chee Tseng</a>·
  <a href="https://yulunalexliu.github.io/">Yu-Lun Liu</a>
</p>

<p align="center">
  National Yang Ming Chiao Tung University<br>
  <sup>*</sup> Equal contribution
</p>

<p align="center">
  <a href="https://samynhn.github.io/LiteCa/">
    <img src="https://img.shields.io/badge/Project-Page-2563EB" alt="Project Page">
  </a>
  <a href="https://huggingface.co/papers/2612.06318">
    <img src="https://img.shields.io/badge/Hugging%20Face-Paper-FFD21E" alt="Hugging Face Papers">
  </a>
  <a href="https://arxiv.org/abs/2612.06318">
    <img src="https://img.shields.io/badge/arXiv-Paper-B31B1B" alt="arXiv paper">
  </a>
  <a href="LICENSE">
    <img src="https://img.shields.io/badge/License-Apache%202.0-C48A00" alt="Apache License 2.0">
  </a>
  <a href="CITATION.cff">
    <img src="https://img.shields.io/badge/Citation-CFF-286DA8" alt="Citation metadata">
  </a>
</p>

![Figure 3. Comparison of module-level caching, residual caching, and LiteCa. The lower panels show Low-Rank Cache Aggregation and Test-Time Correction.](assets/figure-3-architecture.png)

## 🔥 Latest News

- **2026-12-17** LiteCa has been accepted to ICLR 2027! 🎉
- **2026-12-03** Released the LiteCa source code.
- **2026-09** Submitted the LiteCa paper for review.
- **2026-08-13** LiteCa supports MiniMax-H3.
- **2026-08-05** LiteCa supports HunyuanVideo 1.0.
- **2026-07-27** LiteCa supports Wan 2.1.
- **2026-07-17** LiteCa supports Qwen-Image-2512.
- **2026-07-09** LiteCa supports FLUX.1-dev.

## Introduction

**LiteCa** is a training-free, plug-and-play framework for memory-efficient feature caching.
It exploits the low-rank temporal structure of Adaptive Layer Normalization (AdaLN) gates to store
one residual cache and $K$ gate-weighted feature caches per retained anchor. At $K=0$, LiteCa reduces
to residual caching. Increasing $K$ gives a closer approximation to module-level caching and
lets users choose how much cache memory to allocate. In image and video experiments, LiteCa
reduces feature-cache memory by **90–99%** relative to module-level caching.

**Test-Time Correction (TTC)** automatically fits a weight for the contribution of each aggregated
feature cache at the full-computation steps already in the host schedule. It applies the fitted
weights at subsequent skip steps. With this correction, LiteCa can outperform both residual
caching and module-level caching in generation quality.

## Quick start

### Install from source

Run these commands from a local checkout of this repository. The first command installs LiteCa
from the checkout and adds the Diffusers and preset dependencies. The example runs FLUX.1-dev
on CUDA and requires access to the checkpoint on Hugging Face.

```bash
python -m pip install -e '.[diffusers,presets]'
python run.py --model flux \
  --prompt 'A cute kitten in a cap labeled "LiteCa" with a vintage camera around its neck.' \
  --output flux.png
```

### Use with Diffusers

Set `pipe` to your [FLUX.1-dev](https://huggingface.co/black-forest-labs/FLUX.1-dev) pipeline.

```python
from liteca import LiteCaConfig, apply_patch

pipe = ...

config = LiteCaConfig(
    gate_rank=1,
    forecast="taylor",
    cache_precision="model",
    warmup_steps=3,
    refresh_interval=3,
)

prompt = 'A cute kitten in a cap labeled "LiteCa" with a vintage camera around its neck.'
with apply_patch(pipe, config):
    image = pipe(prompt).images[0]
```

The single and batch runners support FLUX.1-dev, Qwen-Image-2512, Wan 2.1 T2V, and HunyuanVideo 1.0.
MiniMax-H3 uses Modular Diffusers. The ComfyUI node supports native FLUX.1 with Euler and CFG 1.

## Options

Pass `LiteCaConfig` and an optional `schedule=` to `apply_patch()`. To start from a
packaged model preset, call `load_model_config("flux")`
or use the corresponding model key. Override its fields with `dataclasses.replace()`.

### Rank and AutoRank

`gate_rank` counts aggregated feature caches in addition to the residual cache.
Rank `0` is residual caching. Rank `1` stores one aggregated cache plus the residual
per stream. Fixed rank is the default.

Use AutoRank to choose how many of the retained directions to apply. It requires TTC
and keeps the configured cache capacity.

```python
auto_config = LiteCaConfig(
    gate_rank=3,
    rank_policy="auto",
    auto_rank_mode="free",
    rank_tolerance=0.02,
)
```

`auto_rank_mode="mono"` can only decrease the active rank. `"free"` can also increase it
back up to `gate_rank`. `rank_tolerance` defines how close the selected prefix's normalized
validation error may be to the minimum.

`rank_scope="per_stream"` gives each stream its own rank budget. Use `"global"` for a
shared budget. On MiniMax-H3, for example, override specific stream ranks from the preset.

```python
from dataclasses import replace
from liteca import load_model_config

h3_config = replace(
    load_model_config("minimax_h3"),
    rank_scope="per_stream",
    stream_ranks={"video": 3, "audio": 1},
)
```

Omitted streams use `gate_rank`. Set `basis_scope="per_stream"` to build separate gate
bases, or use the default `"shared"` basis.

### Forecasters

| `forecast` | Behavior |
| --- | --- |
| `reuse` | Keeps the latest anchor only. |
| `taylor`, `hermite`, `ema` | Selects the feature forecaster. |

`max_order` caps Taylor and Hermite extrapolation. EMA uses at most `max_order + 1`
anchors, and `ema_alpha` controls the weight of each new anchor in the average.

### Cache schedule

The cache schedule chooses which denoising steps recompute the cached blocks. The
Diffusers scheduler still advances at every denoising step.

| Schedule | How to select it |
| --- | --- |
| Fixed | Omit `schedule=` to use `warmup_steps` and `refresh_interval` from `LiteCaConfig`, or pass `AnchorSchedule(warmup_steps=3, refresh_interval=6)`. Set `refresh_interval=1` for all-full inference. |
| Manual | Pass `AnchorSteps((0, 1, 4, 8, 11))` for a 12-step run. Indices are zero-based, strictly increasing, and start at 0. |
| Dynamic | Pass a `DynamicSchedule` with a probe and a policy that returns `FULL` or `SKIP`. Probes can read the latent, a block input, or a block output. |

This dynamic example uses the first block's output to decide when to refresh the cache on FLUX.

```python
from liteca.schedules.cgtaylor import block_prediction_schedule

schedule = block_prediction_schedule(threshold=0.03)
with apply_patch(pipe, config, schedule=schedule):
    image = pipe(prompt, num_inference_steps=50).images[0]
```

### Test-Time Correction and precision

| Option | Behavior |
| --- | --- |
| `correction="ttc"` | Fits the gate correction weights at full steps. Use `"fixed"` for unit weights. |
| `coefficient_bounds`, `ridge`, `fit_min_gap` | Set the TTC coefficient range, ridge penalty, and minimum step gap between anchors for a fit. |
| `cache_precision` | `"model"` uses the transformer's dtype for the cache and gate basis. `"reference"` uses the adapter's reference arithmetic. |

### Command line

`run.py` and `run_batch.py` load LiteCa settings from the selected model's YAML preset.
Use the Python API above to override rank, forecaster, or cache schedule for a run.

| Option | Behavior |
| --- | --- |
| `--model`, `--model-id` | Select a model preset and optionally override its checkpoint. |
| `--steps`, `--seed`, `--device` | Set the inference step count, seed, and device. |
| `--width`, `--height`, `--frames` | Override output dimensions or video length. |
| `--dtype`, `--formal-precision` | Override checkpoint precision or use the paper settings. Choose at most one. |
| `--cpu-offload` | Move a stage's weights back to CPU after GPU execution. |
| `--local-files-only`, `--no-liteca` | Restrict checkpoint loading to local files, or run the uncached baseline. |
| `--prompt`, `--output` | Set the prompt and output path for `run.py`. |
| `--prompts`, `--output-dir`, `--stage` | Configure staged batch inference in `run_batch.py`. Stages are `all`, `encode`, `diffusion`, and `decode`. |

## 🔒 License

LiteCa is distributed under the [Apache License 2.0](LICENSE).
See [NOTICE](NOTICE) for copyright and attribution.

## 📖 Citation

If you find LiteCa is useful in your research or applications, please consider giving us a star ⭐ and citing it by the following BibTeX entry.

```bibtex
@inproceedings{liteca2027,
  title     = {LiteCa: Memory-Efficient Feature Caching
               for Diffusion Acceleration},
  author    = {Mian-Heng Shan and Cheng-De Fan and Cheng-Yu Yang
               and Cheng-Kuan Lin and Yu-Chee Tseng and Yu-Lun Liu},
  booktitle = {International Conference on Learning Representations},
  year      = {2027},
  url       = {https://arxiv.org/abs/2612.06318}
}
```
