# SPDX-License-Identifier: Apache-2.0
#
# LiteCa method and runtime: Mian-Heng Shan et al.,
# "LiteCa: Memory-Efficient Feature Caching for Diffusion Acceleration"
# https://github.com/samynhn/LiteCa (Apache-2.0), arXiv:2612.06318
#
# This file is an original ComfyUI MiniMax-H3 binding for that runtime.
# It is NOT verified on a real GPU yet. See README.md.

"""Bind ComfyUI's native MiniMax-H3 DiT to the LiteCa runtime.

ComfyUI's H3 differs from the Diffusers module LiteCa ships an adapter for:

- blocks are ``model.blocks`` (DiTBlock), hidden state is a 2D packed
  sequence ``[seq, hidden]`` (text | audio | video segments), mutated
  in place by gated residuals;
- ``DiTBlock.forward(x, t_emb, mod_segments, rope_freqs, ...)`` and
  ``adaln_proj`` returns 6 tensors of ``[unique_t * 3, hidden]`` where
  the modulation row is ``timestep_row * 3 + modality_tag``
  (video 0, text 1, audio 2);
- video and audio run on different sigma shifts (default 12 / 3), so
  the audio timestep label is derived from the video sigma;
- pruned checkpoints are curve-form: no time embedder, ``t_emb`` is an
  interpolated coordinate of ``adaln_t_table`` and the AdaLN linears
  span that small basis. ``model._time_embedding`` handles both forms;
- the MLP runs in two halves above 8192 tokens, so its forward hook
  fires twice per block (handled in ``__init__.py``'s region subclass);
- the readout head is ``final_layer`` (RMSNorm + AdaLN shift/scale +
  fp32 video/audio heads), not Diffusers' norm_out/proj_out pair.

Scope of this first version: plain text-to-video+audio, batch 1,
CFG 1, native Euler, no keyframe/reference rows, no denoise masks,
no block patches (ControlNet / sparse attention), no context windows.
Anything else raises a clear error instead of silently mis-caching.
"""

from collections.abc import Mapping
from dataclasses import dataclass

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from liteca.bindings.model import (
    BlockBinding,
    BlockLayout,
    BlockOutput,
    FeatureTap,
    GateTap,
    ModelInputs,
    StreamLayout,
)
from liteca.errors import IntegrationNotImplementedError

_VIDEO, _TEXT, _AUDIO = 0, 1, 2
_MODALITIES = 3
_TTC_SAMPLES = 256
_SEG_TAG = {"text": _TEXT, "video": _VIDEO, "audio": _AUDIO}


def _time_shift_sigma(sigma: Tensor, from_shift: float, to_shift: float) -> Tensor:
    # Same reparameterisation as comfy.ldm.minimax.model.time_shift_sigma.
    base = sigma / (from_shift + sigma * (1.0 - from_shift))
    return to_shift * base / (1.0 + (to_shift - 1.0) * base)


@dataclass(frozen=True, kw_only=True)
class _PackedInputs(ModelInputs):
    seq_len: int
    token_tags: Tensor
    mod_rows: Tensor
    rows: tuple[Tensor, Tensor, Tensor]  # video, text, audio row indices
    video_t_row: int
    audio_t_row: int
    sigma: float


@dataclass(frozen=True)
class _PackedGateTap(GateTap):
    def select(
        self, gates: BlockOutput, inputs: ModelInputs | None = None
    ) -> tuple[Tensor, ...]:
        assert isinstance(inputs, _PackedInputs)
        if not isinstance(gates, tuple):
            raise TypeError("MiniMax-H3 AdaLN returns a tuple of modulation tensors")
        return tuple(gates[index].index_select(0, inputs.mod_rows) for index in self.indices)


@dataclass(frozen=True)
class _PackedFeatureTap(FeatureTap):
    def select_weights(
        self, weights: tuple[Tensor, ...], inputs: ModelInputs
    ) -> tuple[Tensor, ...]:
        assert isinstance(inputs, _PackedInputs)
        # Basis weights are per modality group: [3, hidden] -> [seq, hidden].
        return tuple(weight.index_select(0, inputs.token_tags) for weight in weights)


@dataclass(frozen=True)
class _Readout:
    """TTC readout through ComfyUI's FinalLayer (sampled rows only)."""

    final_layer: nn.Module
    t_emb: Tensor
    outputs: tuple[tuple[Tensor, int, nn.Linear], ...]  # rows, t_row, head

    def _shift_scale(self) -> tuple[Tensor, Tensor]:
        shift, scale = self.final_layer.adaln_proj(self.t_emb)
        return shift, scale

    def evaluate(self, hidden: Tensor) -> Tensor:
        shift, scale = self._shift_scale()
        parts = []
        for rows, t_row, head in self.outputs:
            h = self.final_layer.norm(hidden.index_select(0, rows))
            h = (h * (1.0 + scale[t_row].to(h.dtype)) + shift[t_row].to(h.dtype)).float()
            parts.append(head(h).float().flatten())
        return torch.cat(parts)

    def jvp_at(self, full_hidden: Tensor, direction: Tensor) -> Tensor:
        _, scale = self._shift_scale()
        norm = self.final_layer.norm
        parts = []
        for rows, t_row, head in self.outputs:
            hidden = full_hidden.index_select(0, rows).float()
            vector = direction.index_select(0, rows).float()
            rms = torch.sqrt((hidden * hidden).mean(-1, keepdim=True) + norm.eps)
            unit = hidden / rms
            tangent = (vector - unit * (unit * vector).mean(-1, keepdim=True)) / rms
            if getattr(norm, "weight", None) is not None:
                weight = norm.weight
                tangent = tangent * weight.to(
                    device=tangent.device, dtype=torch.float32
                )
            gains = scale[t_row].float()
            head_weight = head.weight.to(device=tangent.device, dtype=torch.float32)
            parts.append(F.linear(tangent * (1.0 + gains), head_weight).flatten())
        return torch.cat(parts)


class _AudioSchedule:
    """Holder so the adapter satisfies LiteCa's packed-schedule protocol."""

    def __init__(self) -> None:
        self.timesteps: Tensor | None = None
        self.step_index: int | None = None


class ComfyMiniMaxH3Adapter:
    branches = ("cond",)
    stream = "packed"
    stream_names = ("video", "text", "audio")
    shared_gate_basis = True
    reference_precision = "packed"

    def __init__(self, model: nn.Module):
        if not getattr(model, "blocks", None) or getattr(model, "final_layer", None) is None:
            raise IntegrationNotImplementedError(
                "LiteCa H3 requires ComfyUI's native MiniMaxH3Model"
            )
        if getattr(model.final_layer, "audio_out", None) is None:
            raise IntegrationNotImplementedError(
                "LiteCa H3 v1 supports the audio+video model, not H3-Image"
            )
        self.model = model
        self.additional_schedulers = (_AudioSchedule(),)
        self._shift_video = float(model.sigma_shift_video)
        self._shift_audio = float(model.sigma_shift_audio)
        self._device: torch.device | None = None
        self._dtype: torch.dtype | None = None
        layout = BlockLayout(
            hidden_arg="x", embedding_arg="t_emb", input_mutated=True
        )
        self.blocks = tuple(BlockBinding(block, layout) for block in model.blocks)
        self.features = tuple(
            _PackedFeatureTap(module)
            for block in model.blocks
            for module in (block.attn, block.mlp)
        )
        self.base_gates = tuple(
            _PackedGateTap(block.adaln_proj, 6, (2, 5)) for block in model.blocks
        )

    # -- inputs ---------------------------------------------------------

    def model_inputs(self, inputs: Mapping[str, object]) -> _PackedInputs:
        x = inputs.get("x")
        timestep = inputs.get("timestep")
        context = inputs.get("context")
        options = inputs.get("transformer_options") or {}
        payload = inputs.get("minimax_payload") or {}
        if (
            not isinstance(x, (list, tuple))
            or len(x) != 2
            or not isinstance(timestep, Tensor)
            or not isinstance(context, Tensor)
            or inputs.get("denoise_mask") is not None
            or inputs.get("audio_denoise_mask") is not None
            or payload.get("keyframes")
            or payload.get("refs")
            or options.get("cond_or_uncond", [0]) != [0]
            or options.get("patches_replace")
            or options.get("context_window") is not None
            or options.get("seamless_tiling")
            or options.get("forecast_cache") is not None
            or options.get("easycache") is not None
        ):
            raise IntegrationNotImplementedError(
                "LiteCa H3 v1 supports plain t2va only: batch 1, CFG 1, "
                "no keyframe/reference rows, no denoise masks, no block "
                "patches, no context windows, no other cache node"
            )
        video, audio = x
        if video.shape[0] != 1:
            raise IntegrationNotImplementedError("LiteCa H3 requires batch size 1")
        self._shift_video = float(
            options.get("minimax_h3_sigma_shift_video", self.model.sigma_shift_video)
        )
        self._shift_audio = float(
            options.get("minimax_h3_sigma_shift_audio", self.model.sigma_shift_audio)
        )
        self._device = video.device
        self._dtype = context.dtype

        layout = payload.get("layout")
        if layout is None:
            from comfy.ldm.minimax.model import PackedLayout

            layout = PackedLayout(
                context.shape[1],
                video.shape[2],
                (video.shape[3] + 1) // 2 * 2,
                (video.shape[4] + 1) // 2 * 2,
                audio.shape[-1],
            )
        segments = layout.segments
        if any(kind not in _SEG_TAG for _, _, kind in segments):
            raise IntegrationNotImplementedError(
                "LiteCa H3 v1 supports plain t2va segments only"
            )

        sigma = float(timestep.flatten()[0]) / 1000.0
        t_video = 1.0 - sigma
        t_audio = 1.0 - float(
            _time_shift_sigma(
                torch.tensor(sigma), self._shift_video, self._shift_audio
            )
        )
        unique_t = sorted({t_video, t_audio})
        t_row = {t: i for i, t in enumerate(unique_t)}
        seg_t = {"text": t_video, "video": t_video, "audio": t_audio}

        device = video.device
        text_tags = payload.get("text_token_tags")
        tags_parts, mod_parts = [], []
        rows: dict[str, Tensor] = {}
        for start, stop, kind in segments:
            rows[kind] = torch.arange(start, stop, device=device)
            if kind == "text" and isinstance(text_tags, Tensor):
                tags = text_tags.view(-1).to(device=device, dtype=torch.long)
                if tags.shape[0] != stop - start:
                    raise IntegrationNotImplementedError(
                        "text_token_tags length does not match the text segment"
                    )
            else:
                tags = torch.full(
                    (stop - start,), _SEG_TAG[kind], device=device, dtype=torch.long
                )
            tags_parts.append(tags)
            mod_parts.append(t_row[seg_t[kind]] * _MODALITIES + tags)
        token_tags = torch.cat(tags_parts)
        mod_rows = torch.cat(mod_parts)

        return _PackedInputs(
            timestep=torch.tensor(
                [t_video, t_video, t_audio], device=device, dtype=torch.float32
            ),
            latent=video,
            text_tokens=context.shape[1],
            conditioning=(context, token_tags),
            layout_key=(tuple(video.shape), tuple(audio.shape), context.shape[1]),
            seq_len=layout.seq_len,
            token_tags=token_tags,
            mod_rows=mod_rows,
            rows=(rows["video"], rows["text"], rows["audio"]),
            video_t_row=t_row[t_video],
            audio_t_row=t_row[t_audio],
            sigma=sigma,
        )

    def validate_timesteps(
        self, inputs: ModelInputs, video_timestep: Tensor, step: int
    ) -> None:
        assert isinstance(inputs, _PackedInputs)
        expected_t_video = float(video_timestep)
        if abs((1.0 - inputs.sigma) - expected_t_video) > 1e-5:
            raise IntegrationNotImplementedError(
                "denoiser sigma does not match the LiteCa schedule grid"
            )

    # -- gates ----------------------------------------------------------

    def gate_tables(self, video_timesteps: Tensor) -> tuple[Tensor, ...]:
        """Gate trajectories per modality group, in (video, text, audio) order.

        Each group is ``[steps, 2 * num_blocks, hidden]`` (attn gate, mlp
        gate per block), matching the feature capture order.
        """
        if self._device is None:
            raise RuntimeError("gate_tables called before the first model forward")
        t_video = video_timesteps.float()
        sigma = 1.0 - t_video
        t_audio = 1.0 - _time_shift_sigma(sigma, self._shift_video, self._shift_audio)
        self.additional_schedulers[0].timesteps = t_audio

        def gates_for(t_values: Tensor, tag: int) -> list[Tensor]:
            t_emb = self.model._time_embedding(
                [float(t) for t in t_values], self._device, self._dtype
            )
            gates = []
            for block in self.model.blocks:
                chunks = block.adaln_proj(t_emb)
                gates.extend(
                    chunks[index][tag::_MODALITIES].float() for index in (2, 5)
                )
            return gates

        # Text and video share the video timestep label; only the tag differs.
        video_gates = gates_for(t_video, _VIDEO)
        text_gates = gates_for(t_video, _TEXT)
        audio_gates = gates_for(t_audio, _AUDIO)
        return tuple(
            torch.stack(gates, dim=1)
            for gates in (video_gates, text_gates, audio_gates)
        )

    # -- readout --------------------------------------------------------

    def stream_layouts(self, inputs: ModelInputs) -> tuple[StreamLayout, ...]:
        assert isinstance(inputs, _PackedInputs)
        return tuple(
            StreamLayout(name, rows, has_readout=name != "text")
            for name, rows in zip(self.stream_names, inputs.rows, strict=True)
        )

    def _readout_for(
        self, t_emb: Tensor, inputs: _PackedInputs, streams: tuple[str, ...]
    ) -> _Readout:
        heads = {
            "video": (inputs.rows[0], inputs.video_t_row, self.model.final_layer.video_out),
            "audio": (inputs.rows[2], inputs.audio_t_row, self.model.final_layer.audio_out),
        }
        outputs = tuple(
            (_sample_rows(heads[name][0]), heads[name][1], heads[name][2])
            for name in streams
        )
        return _Readout(self.model.final_layer, t_emb, outputs)

    def stream_readouts(
        self, block_inputs: Mapping[str, object], inputs: ModelInputs
    ) -> Mapping[str, _Readout]:
        assert isinstance(inputs, _PackedInputs)
        t_emb = block_inputs["t_emb"]
        assert isinstance(t_emb, Tensor)
        return {
            name: self._readout_for(t_emb, inputs, (name,))
            for name in ("video", "audio")
        }

    def readout(
        self,
        block_inputs: Mapping[str, object],
        *,
        model_inputs: ModelInputs | None = None,
    ) -> _Readout:
        assert isinstance(model_inputs, _PackedInputs)
        t_emb = block_inputs["t_emb"]
        assert isinstance(t_emb, Tensor)
        return self._readout_for(t_emb, model_inputs, ("video", "audio"))


def _sample_rows(rows: Tensor) -> Tensor:
    offsets = torch.linspace(
        0, len(rows) - 1, min(len(rows), _TTC_SAMPLES), device=rows.device
    ).long()
    return rows.index_select(0, offsets)
