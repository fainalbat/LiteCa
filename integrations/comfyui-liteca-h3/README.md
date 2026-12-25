# LiteCa Patch (MiniMax-H3) for ComfyUI

ComfyUI custom node that applies [LiteCa](https://github.com/samynhn/LiteCa)
(Mian-Heng Shan et al., "LiteCa: Memory-Efficient Feature Caching for
Diffusion Acceleration", arXiv:2612.06318, Apache-2.0) to ComfyUI's
native MiniMax-H3 model, including INT8-quantized checkpoints.

**Status: unverified.** Written from source audit only; not yet run on a
real GPU. Expect bugs on first contact. See `../AUDIT.md` for the audit
and `../CODEX-TASK-LITECA-H3.md` for the verification plan.

## Install

1. Install the LiteCa runtime into ComfyUI's Python environment:

   ```
   pip install git+https://github.com/samynhn/LiteCa.git
   ```

   (Pin a commit once you have a working combination; this node uses
   LiteCa internals and may break on upstream changes.)

2. Copy this folder into `ComfyUI/custom_nodes/comfyui-liteca-h3/`.

3. Restart ComfyUI. The node appears as **LiteCa Patch (MiniMax-H3)**
   under `model_patches`. Wire it between the model loader / LoRAs and
   the sampler, like Forecast Cache. Do not combine with Forecast
   Cache / EasyCache.

## Requirements (v1)

- Native MiniMax-H3 (audio+video), plain text-to-video+audio
- Batch 1, CFG 1, native Euler sampler
- No keyframe/reference conditioning, no denoise masks, no context
  windows, no ControlNet / sparse-attention block patches

Anything else raises a clear error rather than silently mis-caching.

## Settings

Defaults are the paper's MiniMax-H3 preset: gate_rank 3,
warmup_steps 8, refresh_interval 5, max_order 1, forecast taylor,
correction ttc. With fewer total steps, lower warmup/refresh or there
will be almost nothing to skip. Cache banks are stored in model dtype
(bf16) to fit 16GB cards.

## License

Apache-2.0. LiteCa method and runtime © Mian-Heng Shan et al.
This binding is an original adapter written against LiteCa's public
runtime interfaces and ComfyUI's model structure.
