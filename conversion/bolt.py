from __future__ import annotations

import json
import math
import re
from collections.abc import Callable, Iterator
from functools import partial
from pathlib import Path

import numpy as np
import torch

from .base import LazyTorchTensor, ModelBase, gguf


_NRV2_PREFIX = re.compile(
    r"language_model\.model\.layers\.(\d+)\.mixer\.(experts|shared_experts\.(?:up|down)_proj)"
)
_Z_PREFIX = re.compile(r"language_model\.model\.layers\.(\d+)\.mixer\.in_proj")
_E2M1 = np.array([0, 0.5, 1, 1.5, 2, 3, 4, 6, 0, -0.5, -1, -1.5, -2, -3, -4, -6], dtype=np.float32)
_E2M1_MIDPOINTS = np.array([0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5], dtype=np.float32)
_E2M1_MIDPOINTS[::2] = np.nextafter(_E2M1_MIDPOINTS[::2], np.float32(np.inf))
_NVFP4_MAX = 448 * 6


def _read_weights(path: Path) -> dict[str, torch.Tensor]:
    return torch.load(path, weights_only=True, mmap=True, map_location="cpu")


def _nrv2_planes(seeds: torch.Tensor, scales: torch.Tensor) -> tuple[np.ndarray, np.ndarray]:
    rows, seed_cols = seeds.shape
    groups, remainder = divmod(seed_cols, 16)
    if seeds.dtype != torch.uint16 or remainder or scales.shape != (rows, groups) or scales.dtype != torch.float8_e4m3fn:
        raise ValueError("Invalid NRV2 seed or signed G128 scale tensor")
    bits = scales.view(torch.uint8).numpy()
    if np.any((bits & 0x7f) == 0x7f):
        raise ValueError("Nonfinite NRV2 scale")
    return seeds.numpy(), bits


def _pack_nrv2(seeds: torch.Tensor, scales: torch.Tensor) -> np.ndarray:
    values, bits = _nrv2_planes(seeds, scales)
    rows, groups = bits.shape
    if groups % 4:
        raise ValueError("GGML NRV2 requires a multiple of 512 columns")
    # A block contains four signed G128 scales followed by their 64 uint16 seeds.
    blocks = np.empty((rows, groups // 4, 132), dtype=np.uint8)
    blocks[:, :, :4] = bits.reshape(rows, groups // 4, 4)
    blocks[:, :, 4:] = values.astype("<u2", copy=False).view(np.uint8).reshape(rows, groups // 4, 128)
    return blocks.reshape(rows, -1)


def _expand_nrv2(seeds: torch.Tensor, scales: torch.Tensor, out: np.ndarray) -> None:
    """Repack one NRV2 matrix as GGML NVFP4 without changing its encoded values."""
    values, bits = _nrv2_planes(seeds, scales)
    rows, groups = bits.shape

    # The B12X codec expands each seed to eight E2M1 nibbles in little-endian order.
    words = values.astype(np.uint32)
    words *= np.uint32(1664525)
    words += np.uint32(1013904223)
    pairs = words.astype("<u4", copy=False).view(np.uint8).reshape(rows, groups * 2, 4, 2, 4)
    first, second = pairs[:, :, :, 0], pairs[:, :, :, 1]
    magnitude = bits & 0x7f

    # GGML stores 4 scale bytes and 32 payload bytes per 64 values.
    blocks = out.reshape(rows, groups * 2, 36)
    blocks[:, :, :4].reshape(rows, groups, 2, 4)[:] = magnitude[:, :, None, None]
    payload = blocks[:, :, 4:].reshape(rows, groups * 2, 4, 8)
    payload[:, :, :, ::2] = (first & 15) | ((second & 15) << 4)
    payload[:, :, :, 1::2] = (first >> 4) | (second & 0xf0)
    signs = (bits >> 7) * np.uint8(0x88)
    payload.reshape(rows, groups, 2, 4, 8)[:] ^= signs[:, :, None, None, None]


def _decode_nvfp4_rows(weight: torch.Tensor, scale: torch.Tensor, scale2: torch.Tensor) -> torch.Tensor:
    if weight.ndim != 2 or weight.dtype != torch.uint8 or scale.dtype != torch.float8_e4m3fn:
        raise ValueError("Expected ModelOpt packed NVFP4 rows")
    if scale.shape != (weight.shape[0], weight.shape[1] // 8) or scale2.numel() != 1:
        raise ValueError("Invalid ModelOpt NVFP4 scales")
    rows = weight.numpy()
    values = np.empty((rows.shape[0], rows.shape[1] * 2), dtype=np.float32)
    values[:, ::2] = _E2M1[rows & 15]
    values[:, 1::2] = _E2M1[rows >> 4]
    values.reshape(*scale.shape, 16)[:] *= (scale.float().numpy() * float(scale2))[:, :, None]
    return torch.from_numpy(values).bfloat16()


def _factor_weights(factors: dict, name: str, rows: int, columns: int, rank: int) -> tuple[torch.Tensor, torch.Tensor]:
    up, down = factors[name]["up"], factors[name]["down"]
    if up.shape != (rows, rank) or down.shape != (rank, columns) or up.dtype != torch.bfloat16 or down.dtype != torch.bfloat16:
        raise ValueError(f"Invalid Bolt low-rank {name} projection")
    return up, down


def _merge_factors(factors: dict, name: str, rows: int, columns: int, rank: int) -> torch.Tensor:
    up, down = _factor_weights(factors, name, rows, columns, rank)
    # Materialize source factors for ordinary GGML matmuls.
    return (up.float() @ down.float()).bfloat16()


def _quantize_factor(weight: torch.Tensor, multiplier: np.float32) -> np.ndarray:
    rows, columns = weight.shape
    qtype = gguf.GGMLQuantizationType.NVFP4
    raw = np.empty(gguf.quant_shape_to_byte_shape((rows, columns), qtype), dtype=np.uint8)
    for first in range(0, rows, 256):
        row_slice = slice(first, first + 256)
        groups = weight[row_slice].float().numpy().reshape(-1, columns // 16, 16)
        # vLLM uses an E4M3 G16 scale and E2M1 round-to-nearest-even. Its CUDA
        # reciprocal is approximate. Use ordinary FP32 division on the CPU.
        local_scale = np.max(np.abs(groups), axis=-1) * np.float32(1 / 6) / multiplier
        scale = torch.from_numpy(np.minimum(local_scale, np.float32(448))).to(torch.float8_e4m3fn)
        d = scale.float().numpy() * multiplier
        inverse = np.divide(1, d, out=np.zeros_like(d), where=d != 0)
        values = groups * inverse[:, :, None]
        codes = np.searchsorted(_E2M1_MIDPOINTS, np.abs(values), side="right").astype(np.uint8)
        codes |= np.signbit(values).astype(np.uint8) << 3
        packed = (codes[:, :, ::2] | (codes[:, :, 1::2] << 4)).reshape(-1, columns // 2)
        raw[row_slice], _ = ModelBase._nvfp4_pack(torch.from_numpy(packed), scale)
    return raw


class BoltSidecars:
    """Convert Bolt 3.6 packed NRV2 and low-rank text weights to existing GGUF types."""

    def __init__(self, dir_model: Path):
        self.dir_model = dir_model.resolve()
        config = json.loads((dir_model / "config.json").read_text(encoding="utf-8"))
        self.config = config["llm_config"]
        self.inner = self.config["mamba_num_heads"] * self.config["mamba_head_dim"]
        nrv2 = json.loads((dir_model / "nrv2-manifest.json").read_text(encoding="utf-8"))
        if nrv2["format"] != "nrv2-v1" or nrv2["mode"] != "packed" or nrv2["group_size"] != 128:
            raise ValueError("Expected a packed NRV2 v1 manifest with G128 scales")
        self.experts = {}
        self.z_proj = {}
        for name, spec in nrv2["layers"].items():
            if isinstance(spec, str):
                match = _NRV2_PREFIX.fullmatch(name)
                if match is None:
                    raise ValueError(f"Unsupported NRV2 projection {name!r}")
                self.experts[int(match[1]), match[2]] = self._path(spec)
            else:
                match = _Z_PREFIX.fullmatch(name)
                if match is None or spec["rows"] != [0, self.inner]:
                    raise ValueError(f"Unsupported NRV2 row slice {name!r}")
                self.z_proj[int(match[1])] = self._path(spec["file"])

        blocks = self.config["block_configs"]
        projections = ("experts", "shared_experts.up_proj", "shared_experts.down_proj")
        expected_experts = {(i, p) for i, block in enumerate(blocks) if block["block_type"] == "moe" for p in projections}
        if self.experts.keys() != expected_experts:
            raise ValueError("Bolt NRV2 sidecars must cover all routed and shared expert projections")
        if self.z_proj.keys() != {i for i, block in enumerate(blocks) if block["block_type"] == "mamba"}:
            raise ValueError("Bolt NRV2 sidecars must cover all Mamba Z projections")

        factor_manifest = json.loads((dir_model / "lowrank" / "manifest.json").read_text(encoding="utf-8"))
        self.ranks = factor_manifest["ranks"]
        if factor_manifest["schema_version"] != 2 or set(self.ranks) != {"x", "out"}:
            raise ValueError("Expected Bolt schema-2 low-rank X and output projections")
        if set(factor_manifest["layers"]) != self.z_proj.keys():
            raise ValueError("Bolt NRV2 Z and low-rank layer sets differ")
        self.factors = {layer: self._path(f"lowrank/layer-{layer:03d}.pt") for layer in self.z_proj}

    def _path(self, filename: str) -> Path:
        path = (self.dir_model / filename).resolve()
        if not path.is_relative_to(self.dir_model) or not path.is_file():
            raise ValueError(f"Missing or invalid Bolt sidecar {filename!r}")
        return path

    def iter_nvfp4(self) -> Iterator[tuple[str, np.ndarray]]:
        for (layer, projection), path in self.experts.items():
            data = _read_weights(path)
            block = self.config["block_configs"][layer]
            hidden = self.config["hidden_size"]
            latent = self.config["moe_latent_size"]
            intermediate = block["moe_intermediate_size"]
            shared = self.config["moe_shared_expert_intermediate_size"]
            if projection == "experts":
                count = block["n_routed_experts"]
                for plane, direction, rows, columns in (
                    ("w13", "up", intermediate, latent), ("w2", "down", latent, intermediate),
                ):
                    seeds, scales = data[f"{plane}_seeds"], data[f"{plane}_scales"]
                    if seeds.shape != (count, rows, columns // 8) or scales.shape != (count, rows, columns // 128):
                        raise ValueError(f"Invalid NRV2 expert shapes in {path} ({direction})")
                    raw = np.empty((count, rows, columns // 64 * 36), dtype=np.uint8)
                    for expert in range(count):
                        _expand_nrv2(seeds[expert], scales[expert], raw[expert])
                    yield f"blk.{layer}.ffn_{direction}_exps.weight", raw
                    del raw
            else:
                direction = projection.split(".")[1].removesuffix("_proj")
                rows, columns = (shared, hidden) if direction == "up" else (hidden, shared)
                seeds, scales = data["seeds"], data["scales"]
                if seeds.shape != (rows, columns // 8):
                    raise ValueError(f"Invalid NRV2 shared expert shape in {path}")
                raw = np.empty((rows, columns // 64 * 36), dtype=np.uint8)
                _expand_nrv2(seeds, scales, raw)
                yield f"blk.{layer}.ffn_{direction}_shexp.weight", raw
                del raw

    def replace_tensors(
        self, tensors: dict[str, Callable[[], torch.Tensor]], *, keep_lowrank: bool = False,
    ) -> dict[int, list[Callable[[], torch.Tensor]]]:
        prefixes = {f"backbone.layers.{layer}.mixer.{proj}" for layer, proj in self.experts}
        for name in list(tensors):
            # Preserve any biases outside the replacement weight planes.
            prefix = name.partition(".experts.")[0] + ".experts" if ".experts." in name else name.rsplit(".", 1)[0]
            if prefix in prefixes and not name.endswith(".bias"):
                del tensors[name]

        inputs = {}
        for layer, path in self.factors.items():
            prefix = f"backbone.layers.{layer}.mixer."
            in_proj = prefix + "in_proj"
            loads = [tensors.pop(in_proj + suffix) for suffix in (".weight", ".weight_scale", ".weight_scale_2")]
            out_proj = prefix + "out_proj"
            for suffix in (".weight_scale", ".weight_scale_2", ".input_scale"):
                tensors.pop(out_proj + suffix, None)
            tensors.pop(in_proj + ".input_scale", None)
            if keep_lowrank:
                inputs[layer] = loads
                del tensors[out_proj + ".weight"]
            else:
                tensors[in_proj + ".weight"] = partial(self._in_proj, layer, loads)
                tensors[out_proj + ".weight"] = partial(self._out_proj, path)
        return inputs

    def _input_parts(
        self, layer: int, loads: list[Callable[[], torch.Tensor]],
    ) -> tuple[dict[str, torch.Tensor], torch.Tensor, torch.Tensor, torch.Tensor]:
        weight, scales, scale2 = (LazyTorchTensor.to_eager(load()) for load in loads)
        columns = self.config["hidden_size"]
        z = _read_weights(self.z_proj[layer])
        x_end = 2 * self.inner
        rows = x_end + 2 * self.config["n_groups"] * self.config["ssm_state_size"] + self.config["mamba_num_heads"]
        if (z["seeds"].shape != (self.inner, columns // 8)
                or weight.shape != (rows, columns // 2) or weight.dtype != torch.uint8
                or scales.shape != (rows, columns // 16) or scales.dtype != torch.float8_e4m3fn
                or scale2.numel() != 1):
            raise ValueError(f"Invalid Bolt input projection shape at layer {layer}")
        return z, weight[x_end:], scales[x_end:], scale2

    def _in_proj(self, layer: int, loads: list[Callable[[], torch.Tensor]]) -> torch.Tensor:
        columns = self.config["hidden_size"]
        z, weight, scales, scale2 = self._input_parts(layer, loads)
        raw = np.empty((self.inner, columns // 64 * 36), dtype=np.uint8)
        _expand_nrv2(z["seeds"], z["scales"], raw)
        z_rows = torch.from_numpy(gguf.dequantize(raw, gguf.GGMLQuantizationType.NVFP4)).bfloat16()
        tail = _decode_nvfp4_rows(weight, scales, scale2)
        x_rows = _merge_factors(_read_weights(self.factors[layer]), "x", self.inner, columns, self.ranks["x"])
        return torch.cat((z_rows, x_rows, tail))

    def _out_proj(self, path: Path) -> torch.Tensor:
        return _merge_factors(_read_weights(path), "out", self.config["hidden_size"], self.inner, self.ranks["out"])

    def iter_mamba_tensors(
        self, inputs: dict[int, list[Callable[[], torch.Tensor]]],
    ) -> Iterator[tuple[str, np.ndarray, gguf.GGMLQuantizationType | None]]:
        hidden = self.config["hidden_size"]
        tiny = np.finfo(np.float32).tiny
        for layer, loads in inputs.items():
            z, tail_weight, tail_scales, input_scale = self._input_parts(layer, loads)
            yield f"blk.{layer}.ssm_in_z.weight", _pack_nrv2(z["seeds"], z["scales"]), gguf.GGMLQuantizationType.NRV2
            tail, _ = ModelBase._nvfp4_pack(tail_weight, tail_scales)

            factors = _read_weights(self.factors[layer])
            for name, stem, rows, columns in (
                ("x", "ssm_in_x", self.inner, hidden),
                ("out", "ssm_out", hidden, self.inner),
            ):
                rank = self.ranks[name]
                up, down = _factor_weights(factors, name, rows, columns, rank)
                maximum = float(down.abs().max())
                # X-down is packed with B/C/dt, using their original multiplier.
                if name == "x":
                    multiplier = np.float32(float(input_scale))
                else:
                    multiplier = np.float32(max(maximum / _NVFP4_MAX, tiny))
                if not math.isfinite(multiplier) or multiplier <= 0 or not math.isfinite(maximum):
                    raise ValueError(f"Invalid Bolt low-rank {name} scale at layer {layer}")
                gain = 2.0 ** math.floor(math.log2(float(multiplier) * _NVFP4_MAX / maximum)) if maximum else 1.0
                padded = (-rank) % 128
                down = torch.nn.functional.pad((down.float() * gain).bfloat16(), (0, 0, 0, padded))
                up = torch.nn.functional.pad((up.float() / gain).bfloat16(), (0, padded))
                up_multiplier = np.float32(max(float(up.abs().max()) / _NVFP4_MAX, tiny))
                if not math.isfinite(up_multiplier):
                    raise ValueError(f"Invalid Bolt low-rank {name} up scale at layer {layer}")

                for direction, matrix, scale in (("down", down, multiplier), ("up", up, up_multiplier)):
                    prefix = f"blk.{layer}.{stem}_{direction}"
                    weight = _quantize_factor(matrix, scale)
                    if name == "x" and direction == "down":
                        weight = np.concatenate((weight, tail))
                    yield prefix + ".weight", weight, gguf.GGMLQuantizationType.NVFP4
                    yield prefix + ".scale", np.array([scale], dtype=np.float32), None
