# SPDX-License-Identifier: Apache-2.0
"""GGUF-quantized Qwen4Exp PLE (n-gram embedding) table.

vLLM's Qwen4Exp keeps the n-gram embedding table in pinned host memory and looks rows
up from the GPU through UVA (``--engram-config '{"cpu_offload": true}'``). Its own
formats are BF16 and FP8, i.e. 51-102 GB for Qwen3.8-Flash-Next; the GGUF stores the
table as IQ4_NL (27 GB). This method keeps the raw GGUF rows in the pinned table:

* the table is ``uint8 [rows, row_bytes]`` and the layer's ``embedding_dim`` is set
  to ``row_bytes``, so vLLM's raw-byte lookup kernel copies whole quantized rows;
* ``dequantize`` turns the looked-up rows into activations with the plugin's GGUF
  dequantize kernel (one row = one n-gram head's ``head_dim`` values);
* the table is filled straight from the GGUF file (chunked memmap copy) in
  ``process_weights_after_loading``; it never goes through the weight iterator,
  which would hold a second full copy in RAM.

``VLLM_GGUF_PLE_STORAGE=file`` keeps the table in the GGUF file instead (NVMe): the
table is a read-only memory map of the tensor's bytes, nothing is pinned or copied
at load, and each lookup gathers its (deduplicated) rows on the CPU from the mapping
and uploads them on vLLM's PLE prefetch stream. Hot rows stay in the page cache,
which the kernel can reclaim for other uses; cold rows cost NVMe reads. The default
(``pinned``) is vLLM's pinned host table with UVA lookups.
"""

from __future__ import annotations

import mmap
import os
import threading
import warnings
from dataclasses import dataclass

import gguf
import numpy as np
import torch
from torch import nn
from vllm.logger import init_logger

from .. import ops
from ..gguf_reader import get_gguf_reader

logger = init_logger("vllm.gguf_plugin.qwen4exp_ple")

_CHUNK_BYTES = 1 << 30


def _file_backed() -> bool:
    storage = os.environ.get("VLLM_GGUF_PLE_STORAGE", "pinned").lower()
    if storage not in ("pinned", "file"):
        raise ValueError(f"VLLM_GGUF_PLE_STORAGE must be pinned or file, not {storage}")
    return storage == "file"


@dataclass(frozen=True)
class _GGUFTable:
    path: str
    offset: int  # absolute file offset of the tensor data
    weight_type: int
    rows: int
    values_per_row: int
    row_bytes: int


_SOURCE: _GGUFTable | None = None


def register_gguf_table(gguf_files, tensor_name: str) -> None:
    """Record where the PLE table lives; called by the adapter before model init."""
    global _SOURCE
    for path in gguf_files:
        reader = get_gguf_reader(path)
        for t in reader.tensors:
            if t.name == tensor_name:
                values, rows = (int(x) for x in t.shape)  # GGUF dims: innermost first
                block, type_size = gguf.GGML_QUANT_SIZES[t.tensor_type]
                _SOURCE = _GGUFTable(
                    path=os.fspath(path),
                    offset=int(t.data_offset),
                    weight_type=int(t.tensor_type),
                    rows=rows,
                    values_per_row=values,
                    row_bytes=values // block * type_size,
                )
                logger.info(
                    "Qwen4Exp PLE table: %s, %d rows x %d values, %s (%.1f GiB)",
                    os.path.basename(path),
                    rows,
                    values,
                    t.tensor_type.name,
                    rows * _SOURCE.row_bytes / 2**30,
                )
                _patch_method_selection()
                return
    raise ValueError(f"{tensor_name} not found in {list(gguf_files)}")


class _FileTable:
    """The PLE table as a read-only map of its GGUF bytes, gathered on the CPU."""

    def __init__(self, src: _GGUFTable):
        self.src = src
        page = mmap.ALLOCATIONGRANULARITY
        start = src.offset // page * page
        self._skip = src.offset - start
        nbytes = src.rows * src.row_bytes
        with open(src.path, "rb") as f:
            self._map = mmap.mmap(
                f.fileno(), self._skip + nbytes, access=mmap.ACCESS_READ, offset=start
            )
        # rows are tiny and scattered: readahead would read pages nobody uses
        self._map.madvise(mmap.MADV_RANDOM)
        self.rows = np.frombuffer(
            self._map, dtype=np.uint8, count=nbytes, offset=self._skip
        ).reshape(src.rows, src.row_bytes)
        self._staging: torch.Tensor | None = None
        self._done: torch.cuda.Event | None = None
        self._lock = threading.Lock()

    def tensor(self) -> torch.Tensor:
        with warnings.catch_warnings():
            # torch warns on read-only arrays; the table is never written
            warnings.simplefilter("ignore", UserWarning)
            return torch.from_numpy(self.rows)

    def lookup(self, ids: torch.Tensor, output: torch.Tensor) -> None:
        """Fill output [*ids.shape, row_bytes] on the current stream."""
        if torch.cuda.is_current_stream_capturing():
            # vLLM runs the PLE prefetch as an eager break of piecewise CUDA graphs,
            # but inside FULL graphs, which cannot replay CPU work
            raise RuntimeError(
                "VLLM_GGUF_PLE_STORAGE=file needs --compilation-config "
                '\'{"cudagraph_mode": "PIECEWISE"}\''
            )
        flat = ids.reshape(-1).to("cpu", torch.int64).numpy()  # waits for the ids
        n = flat.shape[0]
        if n == 0:
            return
        with self._lock:
            if self._done is not None:
                # the previous upload may still read the staging buffer
                self._done.synchronize()
            if self._staging is None or self._staging.shape[0] < n:
                self._staging = torch.empty(
                    (max(n, 4096), self.src.row_bytes),
                    dtype=torch.uint8,
                    pin_memory=True,
                )
                self._done = torch.cuda.Event()
            staging = self._staging[:n].numpy()
            valid = (flat >= 0) & (flat < self.src.rows)
            unique, inverse = np.unique(np.where(valid, flat, 0), return_inverse=True)
            np.take(self.rows[unique], inverse, axis=0, out=staging)
            staging[~valid] = 0
            output.view(n, -1).copy_(self._staging[:n], non_blocking=True)
            self._done.record()


_FILE_TABLE: _FileTable | None = None


def _patch_file_backed_lookup(ne) -> None:
    """Route vLLM's pinned-host PLE class to the file table when it holds one."""
    cls = ne.Qwen4ExpPLEPinnedHostEmbedding
    if getattr(cls, "_gguf_file_patched", False):
        return
    accelerator_view = ne.get_accelerator_view_from_cpu_tensor

    def get_accelerator_view_from_cpu_tensor(tensor):
        if getattr(tensor, "_gguf_file_backed", False):
            # not pinned, so no UVA view; _lookup gathers on the CPU instead. The
            # prefetch path only reads the view's device.
            return torch.empty(0, dtype=torch.uint8, device=torch.cuda.current_device())
        return accelerator_view(tensor)

    ne.get_accelerator_view_from_cpu_tensor = get_accelerator_view_from_cpu_tensor
    original_lookup = cls._lookup

    def _lookup(self, input_ids, output=None):
        if getattr(self.weight, "_gguf_file_backed", False):
            if self.tp_size != 1:
                raise NotImplementedError("file-backed GGUF PLE table needs TP 1")
            if output is None:
                output = torch.empty(
                    (*input_ids.shape, self.weight.shape[1]),
                    dtype=self.weight.dtype,
                    device=input_ids.device,
                )
            _FILE_TABLE.lookup(input_ids, output)
            return output
        return original_lookup(self, input_ids, output)

    cls._lookup = _lookup
    cls._gguf_file_patched = True


def _patch_method_selection() -> None:
    from vllm.models.qwen4_exp.common import ngram_embedding as ne

    if _file_backed():
        _patch_file_backed_lookup(ne)
    cls = ne.Qwen4ExpPLEEmbeddingMethod
    if getattr(cls, "_gguf_patched", False):
        return
    original = cls.from_quant_config

    def from_quant_config(quant_config, prefix, embedding_dtype=None):
        from .config import GGUFConfig

        if isinstance(quant_config, GGUFConfig):
            return _make_method(ne)()
        return original(quant_config, prefix, embedding_dtype)

    cls.from_quant_config = staticmethod(from_quant_config)
    cls._gguf_patched = True


def _make_method(ne):
    class GGUFPLEEmbeddingMethod(ne.Qwen4ExpPLEEmbeddingMethod):
        """Raw GGUF rows in the PLE table, dequantized after lookup."""

        def create_weights(
            self,
            layer: nn.Module,
            input_size_per_partition: int,
            output_partition_sizes: list[int],
            input_size: int,
            output_size: int,
            params_dtype: torch.dtype,
            **extra_weight_attrs,
        ):
            del input_size, output_size, params_dtype, extra_weight_attrs
            src = _SOURCE
            if src is None:
                raise RuntimeError(
                    "GGUF PLE table was not registered before model init"
                )
            if input_size_per_partition != src.values_per_row:
                raise ValueError(
                    f"PLE head_dim {input_size_per_partition} != GGUF row "
                    f"width {src.values_per_row}"
                )
            rows = sum(output_partition_sizes)
            if rows < src.rows:
                raise ValueError(f"PLE table has {rows} rows, GGUF {src.rows}")
            if _file_backed():
                global _FILE_TABLE
                if _FILE_TABLE is None or _FILE_TABLE.src != src:
                    _FILE_TABLE = _FileTable(src)
                # only the GGUF's rows: the padding rows are never looked up
                weight = nn.Parameter(_FILE_TABLE.tensor(), requires_grad=False)
                weight._gguf_file_backed = True
            else:
                weight = nn.Parameter(
                    layer.allocate_embedding_weight(rows, src.row_bytes, torch.uint8),
                    requires_grad=False,
                )
            layer.register_parameter("weight", weight)
            # vLLM's pinned lookup copies embedding_dim * element_size bytes per row
            layer.embedding_dim = src.row_bytes
            layer.gguf_values_per_row = src.values_per_row
            layer.gguf_weight_type = src.weight_type

        def embedding(self, layer: nn.Module, input_: torch.Tensor) -> torch.Tensor:
            return torch.index_select(layer.weight, 0, input_.reshape(-1)).view(
                *input_.shape, layer.weight.shape[1]
            )

        def dequantize(
            self, layer: nn.Module, embeddings: torch.Tensor, output_dtype: torch.dtype
        ) -> torch.Tensor:
            row_bytes = layer.weight.shape[1]
            quant = embeddings.reshape(-1, row_bytes).contiguous()
            values = ops.ggml_dequantize(
                quant,
                layer.gguf_weight_type,
                layer.gguf_values_per_row,
                quant.shape[0],
                output_dtype,
            )
            return values.reshape(*embeddings.shape[:-1], -1)

        def process_weights_after_loading(self, layer: nn.Module) -> None:
            src = _SOURCE
            if getattr(layer.weight, "_gguf_file_backed", False):
                logger.info(
                    "Qwen4Exp PLE table stays in %s (%.1f GiB, file-backed lookups)",
                    os.path.basename(src.path),
                    src.rows * src.row_bytes / 2**30,
                )
                return
            dst = layer.weight.data.view(-1)
            total = src.rows * src.row_bytes
            data = np.memmap(
                src.path, dtype=np.uint8, mode="r", offset=src.offset, shape=(total,)
            )
            for start in range(0, total, _CHUNK_BYTES):
                end = min(start + _CHUNK_BYTES, total)
                dst[start:end].copy_(
                    torch.from_numpy(np.ascontiguousarray(data[start:end]))
                )
            dst[total:].zero_()
            del data
            logger.info(
                "Filled Qwen4Exp PLE table from GGUF (%.1f GiB, %s)",
                total / 2**30,
                "pinned host" if not dst.is_cuda else "device",
            )

    return GGUFPLEEmbeddingMethod
