# SPDX-License-Identifier: Apache-2.0
#
# LiteCa method and runtime: Mian-Heng Shan et al.,
# "LiteCa: Memory-Efficient Feature Caching for Diffusion Acceleration"
# https://github.com/samynhn/LiteCa (Apache-2.0), arXiv:2612.06318
#
# Original ComfyUI MiniMax-H3 binding for that runtime.
# NOT verified on a real GPU yet. See README.md.

"""ComfyUI custom node: LiteCa Patch (MiniMax-H3).

Requires the ``liteca`` package in ComfyUI's Python environment:
    pip install git+https://github.com/samynhn/LiteCa.git
"""

from collections.abc import Callable
from dataclasses import dataclass

import torch
from torch import Tensor

from liteca.backends.model_hooks import bind_model
from liteca.config import LiteCaConfig
from liteca.errors import IntegrationNotImplementedError
from liteca.framework.assembly import assemble
from liteca.framework.denoising import DenoisingRegion

from .adapter import ComfyMiniMaxH3Adapter


class _H3Region(DenoisingRegion):
    """DenoisingRegion that tolerates ComfyUI H3's chunked MLP.

    Above 8192 packed tokens DiTBlock calls ``block.mlp`` on two halves,
    so the mlp feature hook fires twice. Buffer the first half and only
    hand the concatenated feature to the runtime.
    """

    def feature(self, index: int, tap) -> Callable:
        observe = super().feature(index, tap)
        buffered: list[Tensor] = []

        def wrapped(module, args, output):
            state = self.forward_state
            if (
                state is not None
                and state.anchor is not False
                and isinstance(output, Tensor)
                and output.ndim == 2
                and output.shape[0] < state.inputs.seq_len
            ):
                buffered.append(output)
                if sum(part.shape[0] for part in buffered) < state.inputs.seq_len:
                    return
                output = torch.cat(buffered, dim=0)
                buffered.clear()
            observe(module, args, output)

        return wrapped


@dataclass(frozen=True)
class _EulerWrapper:
    assembly: object
    euler: Callable

    def __call__(
        self,
        executor,
        guider,
        sigmas: Tensor,
        extra_args: dict,
        callback,
        noise: Tensor,
        latent_image: Tensor | None = None,
        denoise_mask: Tensor | None = None,
        disable_pbar: bool = False,
    ):
        sampler = executor.class_obj
        if (
            getattr(sampler, "sampler_function", None) is not self.euler
            or sampler.extra_options.get("s_churn", 0)
            or denoise_mask is not None
            or getattr(guider, "cfg", None) != 1.0
            or guider.inner_model.diffusion_model is not self.assembly.adapter.model
        ):
            raise IntegrationNotImplementedError(
                "LiteCa H3 requires native Euler, CFG 1 and one unmasked model"
            )
        if len(sigmas) < 2 or not bool(torch.all(sigmas[:-1] > sigmas[1:])):
            raise IntegrationNotImplementedError(
                "LiteCa H3 requires a strictly decreasing Euler sigma grid"
            )

        region = _H3Region(self.assembly)
        # Schedule timesteps are the video timestep labels t = 1 - sigma.
        timesteps = (1.0 - sigmas[:-1]).float()
        region.begin(timesteps, sigmas[:-1])
        cleanup: list[Callable[[], None]] = []

        def current_step() -> int:
            if region.seen:
                if region.expected_step + 1 >= len(timesteps):
                    raise RuntimeError("unexpected H3 forward after the last Euler step")
                # Euler calls the denoiser once per step; the next model
                # call means the previous latent update has completed.
                region.commit_step(region.prepare_step())
            return region.expected_step

        try:
            bind_model(region, current_step, cleanup)
            result = executor(
                guider,
                sigmas,
                extra_args,
                callback,
                noise,
                latent_image,
                denoise_mask,
                disable_pbar,
            )
            if region.expected_step != len(timesteps) - 1:
                raise RuntimeError("ComfyUI Euler ended before the last LiteCa step")
            region.commit_step(region.prepare_step())
            return result
        finally:
            region.reset()
            for restore in reversed(cleanup):
                restore()


def _clone_with_cache(model, config: LiteCaConfig):
    from comfy.k_diffusion.sampling import sample_euler
    from comfy.ldm.minimax.model import MiniMaxH3Model
    from comfy.patcher_extension import WrappersMP

    transformer = model.get_model_object("diffusion_model")
    if type(transformer) is not MiniMaxH3Model:
        raise IntegrationNotImplementedError(
            "LiteCa H3 requires ComfyUI's native MiniMaxH3Model"
        )
    wrapper_key = "liteca_h3"
    if model.get_wrappers(WrappersMP.SAMPLER_SAMPLE, wrapper_key):
        raise RuntimeError("a LiteCa H3 patch is already installed")
    assembly = assemble(ComfyMiniMaxH3Adapter(transformer), config)
    wrapped = model.clone()
    wrapped.add_wrapper_with_key(
        WrappersMP.SAMPLER_SAMPLE,
        wrapper_key,
        _EulerWrapper(assembly, sample_euler),
    )
    return wrapped


class LiteCaH3Patch:
    CATEGORY = "model_patches"
    RETURN_TYPES = ("MODEL",)
    FUNCTION = "patch"

    @classmethod
    def INPUT_TYPES(cls):
        # Defaults are the paper's MiniMax-H3 preset
        # (LiteCa-TS FE8/N5/O1, gate rank 3, TTC correction).
        return {
            "required": {
                "model": ("MODEL",),
                "gate_rank": ("INT", {"default": 3, "min": 0, "max": 8}),
                "warmup_steps": ("INT", {"default": 8, "min": 1}),
                "refresh_interval": ("INT", {"default": 5, "min": 1}),
                "max_order": ("INT", {"default": 1, "min": 0, "max": 2}),
                "forecast": (["taylor", "hermite", "ema", "reuse"],),
                "correction": (["ttc", "fixed"],),
            }
        }

    def patch(
        self,
        model,
        gate_rank,
        warmup_steps,
        refresh_interval,
        max_order,
        forecast,
        correction,
    ):
        config = LiteCaConfig(
            gate_rank=gate_rank,
            rank_scope="global",
            forecast=forecast,
            max_order=max_order,
            warmup_steps=warmup_steps,
            refresh_interval=refresh_interval,
            correction=correction,
            # bf16 banks/residual; fp32 reference precision would cost
            # roughly 2x the cache VRAM on a 16GB card.
            cache_precision="model",
        )
        return (_clone_with_cache(model, config),)


NODE_CLASS_MAPPINGS = {"LiteCaH3Patch": LiteCaH3Patch}
NODE_DISPLAY_NAME_MAPPINGS = {"LiteCaH3Patch": "LiteCa Patch (MiniMax-H3)"}
