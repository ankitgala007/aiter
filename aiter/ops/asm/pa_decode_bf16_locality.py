# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""Opt-in head-pair routing for single-token head-major FP8 paged attention."""

from typing import TYPE_CHECKING

import torch

from aiter import dtypes
from aiter.jit.core import compile_ops
from aiter.jit.utils.asm_guard import is_gfx1250_asm_supported, require_gfx1250_asm
from aiter.jit.utils.build_targets import is_gfx1250_family
from aiter.jit.utils.chip_info import get_gfx_runtime_for_device

if TYPE_CHECKING:
    from ..attention import PaDecodeBf16Metadata


_KV_HEADS = 4
_WORKERS = 256
_READERS_PER_WORKER = 2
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
_POLICIES = {"fixed": 0, "local": 1, "auto": 2}  # pa_q1::Policy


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


@compile_ops(
    "module_pa_decode_bf16_asm",
    fc_name="pa_decode_bf16_hm_local_records",
    ffi_type="ctypes",
)
def _pa_hm_local_records(
    base: torch.Tensor,
    indices: torch.Tensor,
    colors: torch.Tensor,
    scores: torch.Tensor,
    records: torch.Tensor,
    table: torch.Tensor | None,
    selected: torch.Tensor,
    max_batch: int,
    policy: int,
) -> None: ...


@compile_ops(
    "module_pa_decode_bf16_asm",
    fc_name="pa_decode_bf16_hm_local_asm",
    ffi_type="ctypes",
)
def _pa_hm_local_asm(
    Q: torch.Tensor,
    K: torch.Tensor,
    V: torch.Tensor,
    context_lens: torch.Tensor,
    kv_indptr: torch.Tensor,
    kv_indices: torch.Tensor,
    work_indptr: torch.Tensor,
    work_info: torch.Tensor,
    split_o: torch.Tensor,
    split_lse: torch.Tensor,
    reduce_indptr: torch.Tensor,
    reduce_partial_map: torch.Tensor,
    request_table: torch.Tensor,
    counters: torch.Tensor,
    records: torch.Tensor,
    out: torch.Tensor,
    sinks: torch.Tensor | None,
    status: torch.Tensor,
    gate: torch.Tensor | None,
    ring_slots: int,
    fuse_mode: int,
    timeout_us: int,
    automatic: bool,
    softmax_scale: float,
    q_scale: float,
    k_scale: float,
    v_scale: float,
    eps: float,
) -> int: ...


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
    """Opt-in locality for single-token full attention on gfx1250 B0+, SPX/NPS1.

    Survey equal-sized, 16 KiB-aligned FP8 head_major layer pools (>=1024 pages)
    once, outside graph capture. Use the ordinary metadata builder if is_supported()
    is false. The paired and automatic kernels require full residency; neither
    supports sliding windows or fuse_mode="off". Order only *unused* IDs before
    assigning slots and writing KV. Never sort an active table::

        homes = aiter.PaDecodeBf16PageHomes([kv0, kv1])
        free_ids = homes.order_free_pages(free_ids)
        # The allocator populates page_table from free_ids before the KV writer.
        m = homes.metadata(page_table, max_batch=B)
        aiter.update_pa_decode_bf16_metadata_(m, lens)
        for q, kv in zip(queries, (kv0, kv1)):
            out = aiter.pa_decode_bf16(q, kv[:, 0], kv[:, 1], page_table, lens,
                                       0.125, None, kv_layout="head_major", metadata=m)

    Keep all buffers alive for the graph lifetime. Refresh after changing lengths
    or page IDs, before reading any layer; keep the IDs fixed until all readers
    finish. Use separate metadata for concurrent streams and re-survey relocated
    pools. Read pa_decode_bf16_metadata_info outside capture.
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

    def metadata(
        self,
        kv_indices: torch.Tensor,
        max_batch: int,
        *,
        row_stride: int | None = None,
        policy: str = "auto",
    ) -> "PaDecodeBf16Metadata":
        """Bind a page table to an empty GPU schedule before capture.

        A contiguous 2-D table has one row per request. Its width in pages
        determines row_stride; an explicit value must match. A 1-D table is
        packed by default (row_stride=0). Pass a positive row_stride for a
        flattened fixed-width table.

        Auto selects head pairs per layer with >=4 scheduled requests and
        >=95% matching 64-token chunks (unknowns count as misses), otherwise
        the four-head loop. Local and fixed force the same paired object for
        A/B testing, with or without the majority vote. Each schedule has its
        own merge counters. Refresh it with update_pa_decode_bf16_metadata_
        before the first launch, then once per step for all bound layers.
        """
        from .. import attention as pa

        if torch.cuda.current_device() != self.device.index:
            raise ValueError("local Q1: allocate metadata on the surveyed device")
        if torch.cuda.is_current_stream_capturing():
            raise RuntimeError("local Q1: allocate metadata before graph capture")
        if policy not in _POLICIES:
            raise ValueError(f"local Q1: unknown routing policy {policy!r}")
        if not 1 <= max_batch <= pa._PA_HM_GPU_MAX:
            raise ValueError(f"local Q1: max_batch must be in [1, {pa._PA_HM_GPU_MAX}]")
        if kv_indices.ndim == 2:
            width = kv_indices.size(1)
            if row_stride is not None and row_stride != width:
                raise ValueError(
                    f"local Q1: row_stride {row_stride} must match the 2-D page table width {width}"
                )
            row_stride = width
        elif kv_indices.ndim == 1:
            if row_stride is None:
                row_stride = 0
        else:
            raise ValueError("local Q1: expected a 1-D or 2-D page table")
        meta = pa.get_pa_decode_bf16_metadata(
            None,
            1,
            _KV_HEADS,
            num_workers=_WORKERS,
            cluster=pa._PA_HM_CLUSTER,
            device=self.device,
            max_batch=max_batch,
            row_stride=row_stride,
            counters=torch.zeros(
                max_batch * (pa._PA_HM_COUNTER_BYTES // 4),
                device=self.device,
                dtype=torch.int32,
            ),
        )
        meta._locality = _PaHmLocality(self, meta, kv_indices, policy)
        return meta


class _PaHmLocality:
    """Per-schedule scratch and storage bindings shared by all surveyed layers."""

    def __init__(
        self,
        homes: PaDecodeBf16PageHomes,
        meta: "PaDecodeBf16Metadata",
        indices: torch.Tensor,
        policy: str,
    ):
        self.homes = homes
        self.indices = indices
        self.identity = (indices.data_ptr(), indices.shape)
        self.row_stride = meta.row_stride
        self.cluster = meta.cluster
        self.policy = _POLICIES[policy]
        self.is_auto = policy == "auto"
        self.variant = "q1_auto" if self.is_auto else "q1_paired"
        self.lens_ptr = None
        self.validate(meta)
        layers = len(homes.caches)
        self.scores = indices.new_empty((layers, _WORKERS, 4))
        self.records = indices.new_empty(
            (layers, _READERS_PER_WORKER * _WORKERS, meta.records.size(1))
        )
        self.selected = indices.new_zeros((layers,))
        self.paired_table = (
            None if self.is_auto else torch.empty_like(meta.request_table)
        )

    def validate(self, meta: "PaDecodeBf16Metadata") -> None:
        idx = self.indices
        if (
            idx.device != self.homes.device
            or idx.dtype != torch.int32
            or not idx.is_contiguous()
            or not 0 < idx.numel() < 2**31
            or (idx.data_ptr(), idx.shape) != self.identity
            or meta.row_stride != self.row_stride
            or torch.cuda.current_device() != self.homes.device.index
            or self.homes.colors.shape != (len(self.homes.caches), self.homes.pages)
        ):
            raise ValueError("local Q1: expected the original int32 device page table")
        if (
            meta.generator != "gpu"
            or meta.q_len != 1
            or meta.kv_heads != _KV_HEADS
            or meta.num_workers != _WORKERS
            or meta.window_left != -1
            or meta.cluster != self.cluster
            or meta.use_q8
            or meta.use_h2
            or meta.records is None
            or meta.status is None
            or meta.fuse_mode not in ("last", "wait")
            or not 3 <= meta.ring_slots <= 6
        ):
            raise ValueError("local Q1: incompatible full decode metadata")

    def update(self, meta: "PaDecodeBf16Metadata", lens: torch.Tensor) -> None:
        _pa_hm_local_records(
            meta._buffer,
            self.indices,
            self.homes.colors,
            self.scores,
            self.records,
            self.paired_table,
            self.selected,
            meta.max_batch,
            self.policy,
        )
        self.lens_ptr = lens.data_ptr()
        self.lens = lens  # Retain the allocation used by the captured update.

    def launch(
        self,
        meta: "PaDecodeBf16Metadata",
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        lens: torch.Tensor,
        indices: torch.Tensor,
        window_left: int,
        out: torch.Tensor,
        sink: torch.Tensor | None,
        gate: torch.Tensor | None,
        fuse_mode: int,
        scales: list[float],
        eps: float,
    ) -> int:
        self.validate(meta)
        layer = self.homes.layers.get(key.data_ptr())
        if (
            layer is None
            or key.size(0) != self.homes.pages
            or self.homes.caches[layer].data_ptr() != key.data_ptr()
            or key.device != self.homes.device
            or window_left != -1
            or (indices.data_ptr(), indices.shape) != self.identity
            or lens.data_ptr() != self.lens_ptr
            or lens.numel() != meta.batch
        ):
            raise ValueError(
                "local Q1: use the surveyed cache, updated lengths and bound page table"
            )
        return _pa_hm_local_asm(
            query,
            key,
            value,
            lens,
            meta.kv_indptr,
            indices,
            meta.work_indptr,
            meta.work_info,
            meta.split_o,
            meta.split_lse,
            meta.reduce_indptr,
            meta.reduce_partial_map,
            meta.request_table if self.is_auto else self.paired_table,
            meta.counters,
            self.records[layer],
            out,
            sink,
            meta.status,
            gate,
            meta.ring_slots,
            fuse_mode,
            int(meta.timeout_us),
            self.is_auto,
            *scales,
            eps,
        )
