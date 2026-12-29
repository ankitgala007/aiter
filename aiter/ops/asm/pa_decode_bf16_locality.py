# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""Setup-time page placement for head-major FP8 KV caches on gfx1250."""

import torch

from aiter import dtypes
from aiter.jit.core import compile_ops
from aiter.jit.utils.asm_guard import is_gfx1250_asm_supported, require_gfx1250_asm
from aiter.jit.utils.build_targets import is_gfx1250_family
from aiter.jit.utils.chip_info import get_gfx_runtime_for_device

_KV_HEADS = 4
_MIN_POOL_PAGES = 1024
_MAX_SURVEY_PAGES = 32768
_PAGES_PER_SHARD = 256
_MAX_SHARDS = 32
_PLANES = 2 * _KV_HEADS
_LINES = 8
_XCCS = 8
_AIDS = 2
_SAMPLE_GROUPS = 2
_MIN_LEAD_TICKS = 2
_UNKNOWN = 2


@compile_ops(
    "module_pa_decode_bf16_asm",
    fc_name="pa_decode_bf16_hm_local_supported",
    ffi_type="ctypes",
)
def _pa_hm_local_supported() -> int: ...


@compile_ops(
    "module_pa_decode_bf16_asm", fc_name="pa_decode_bf16_hm_survey", ffi_type="ctypes"
)
def _pa_hm_survey(
    cache: torch.Tensor, latency: torch.Tensor, location: torch.Tensor
) -> None: ...


def _classify_pages(
    latency: torch.Tensor, xcc: torch.Tensor, pages: int
) -> torch.Tensor:
    """Return the preferred AID of even heads, or 2 if any plane is ambiguous."""
    # Dispatch may rotate readers independently for each (shard, plane, line).
    ids, order = xcc.sort(dim=-1)
    if not (ids == torch.arange(_XCCS, device=xcc.device)).all():
        raise RuntimeError(f"local Q1: page survey did not cover all {_XCCS} XCCs")
    times = latency.gather(-1, order.expand_as(latency)).flatten(0, 1)[:pages]
    # Each independent sample has four lines x four XCCs per AID.
    samples = (
        times.view(
            pages,
            _PLANES,
            _SAMPLE_GROUPS,
            _LINES // _SAMPLE_GROUPS,
            _AIDS,
            _XCCS // _AIDS,
        )
        .transpose(3, 4)
        .flatten(-2)
    )
    values = samples.sort(dim=-1).values
    mid = values.size(-1) // 2
    median2 = values[..., mid - 1].long() + values[..., mid]
    color = median2[:, 0, 0].argmin(dim=-1)
    delta = median2[..., 1] - median2[..., 0]
    parity = torch.arange(_PLANES, device=xcc.device) & 1
    prefer_first = (color[:, None] ^ parity) == 0
    margin = torch.where(prefer_first[..., None], delta, -delta)
    reliable = ((median2.amin(dim=-1) > 0) & (margin >= 2 * _MIN_LEAD_TICKS)).all(
        dim=(1, 2)
    )
    return torch.where(reliable, color, _UNKNOWN).int()


def _survey_pages(cache: torch.Tensor) -> torch.Tensor:
    pages = len(cache)
    shards = min(_MAX_SHARDS, max(1, pages // _PAGES_PER_SHARD))
    shape = (shards, _PLANES, _LINES, _XCCS)
    latency = torch.zeros(
        (-(-pages // shards), *shape), dtype=torch.int32, device=cache.device
    )
    xcc = torch.empty(shape, dtype=torch.int32, device=cache.device)
    _pa_hm_survey(cache, latency, xcc)
    return _classify_pages(latency, xcc, pages)


class PaDecodeBf16PageHomes:
    """Survey preferred memory domains for KV pages on gfx1250 B0+, SPX/NPS1.

    Survey equal-sized, 16 KiB-aligned FP8 head_major layer pools (>=1024 pages)
    once, outside graph capture. Order only *unused* IDs before assigning slots
    and writing KV. Never sort an active table::

        homes = aiter.PaDecodeBf16PageHomes([kv0, kv1])
        free_ids = homes.order_free_pages(free_ids)

    This does not move KV data or change decode. Re-survey after relocating a
    pool. Leave the allocator's order unchanged if is_supported() is false.
    """

    @staticmethod
    def is_supported() -> bool:
        """Check the current device, partition and stream before allocating pools."""
        return (
            torch.version.hip is not None
            and torch.cuda.is_available()
            and is_gfx1250_family(get_gfx_runtime_for_device())
            and is_gfx1250_asm_supported()
            and bool(_pa_hm_local_supported())
        )

    def __init__(self, caches: list[torch.Tensor]):
        from ..attention import _PA_HM_HEAD_BYTES

        if not 1 <= len(caches) <= 65535:
            raise ValueError("local Q1: expected 1 to 65535 layer pools")
        require_gfx1250_asm("PaDecodeBf16PageHomes")
        if torch.cuda.is_available() and torch.cuda.is_current_stream_capturing():
            raise RuntimeError("local Q1: survey pools before graph capture")
        if not self.is_supported():
            raise ValueError(
                "local Q1 requires gfx1250 B0+ with 256 CUs, SPX/NPS1, "
                "cluster launch support and an unmasked stream"
            )
        self.device = torch.device("cuda", torch.cuda.current_device())
        self.caches = tuple(caches)
        self.pages = caches[0].size(0) if caches[0].ndim else 0
        self.layers = {}
        for layer, cache in enumerate(caches):
            if (
                cache.device != self.device
                or cache.dtype != dtypes.fp8
                or not cache.is_contiguous()
                or cache.shape != (self.pages, 2, _KV_HEADS, _PA_HM_HEAD_BYTES)
                or not _MIN_POOL_PAGES <= self.pages < 2**31
                or cache.data_ptr() % _PA_HM_HEAD_BYTES
            ):
                raise ValueError(
                    f"local Q1 requires equal {_PA_HM_HEAD_BYTES}-byte-aligned FP8 "
                    f"[P,2,{_KV_HEADS},{_PA_HM_HEAD_BYTES}] pools on the current "
                    f"device, P >= {_MIN_POOL_PAGES}"
                )
            if cache.data_ptr() in self.layers:
                raise ValueError("local Q1: duplicate layer pool")
            self.layers[cache.data_ptr()] = layer
        self.colors = torch.empty(
            (len(caches), self.pages), device=self.device, dtype=torch.int32
        )
        # Evict warm lines with unrelated, non-constant data. Never write to KV.
        gen = torch.Generator(device=self.device).manual_seed(38)
        for cache, colors in zip(self.caches, self.colors):
            torch.empty(512 << 20, dtype=torch.uint8, device=self.device).random_(
                0, 126, generator=gen
            )
            for part, dst in zip(
                cache.split(_MAX_SURVEY_PAGES), colors.split(_MAX_SURVEY_PAGES)
            ):
                dst.copy_(_survey_pages(part))

    def order_free_pages(self, free: torch.Tensor) -> torch.Tensor:
        """Return free IDs stably ordered by their tuple of layer colors."""
        if torch.cuda.current_device() != self.device.index:
            raise ValueError("local Q1: order pages on the surveyed device")
        if torch.cuda.is_current_stream_capturing():
            raise RuntimeError("local Q1: order free pages before graph capture")
        if (
            free.device != self.device
            or free.ndim != 1
            or free.dtype != torch.int32
            or (free < 0).any()
            or (free >= self.pages).any()
            or free.unique().numel() != free.numel()
        ):
            raise ValueError("local Q1: expected unique, in-range int32 free page IDs")
        for colors in reversed(self.colors.unbind()):
            free = free[colors[free.long()].argsort(stable=True)]
        return free
