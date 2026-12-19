"""Lightweight CPU inference of the frozen PyTorch TemporalQuantileNet.

The exported state dictionary is checked against release metadata. No serialized
Python objects or user-supplied models are executed. The CI parity test compares
all 1,200 published next-day input series to the canonical PyTorch runtime.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
from scipy.special import erf, expit


def blend(q, rolling, weight):
    delta = (1 - weight) * (rolling - q[..., 1])
    return np.maximum(q + delta[..., None], 0)


def calibration_interval(q, scale, margins):
    extra = scale[:, None] * margins[None, :]
    return np.maximum(q[..., 0] - extra, 0), q[..., 2] + extra


def _sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def export_manifest(artifacts: Path, weights: Path):
    """Bind a portable JSON export to the release's source tensor archive."""
    manifest = {"format": "TemporalQuantileNet-state-dict-v1",
                "weights_sha256": _sha(weights),
                "source_sha256": _sha(artifacts / "temporal_weights.pt")}
    (artifacts / "portable_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    return manifest


class PortableTemporal:
    def __init__(self, artifacts: Path, weights: Path, width: int, canonical_manifest: dict):
        meta = json.loads((artifacts / "portable_manifest.json").read_text())
        if (meta.get("format") != "TemporalQuantileNet-state-dict-v1"
            or meta.get("weights_sha256") != _sha(weights)
            or meta.get("source_sha256") != canonical_manifest["files"]["temporal_weights.pt"]["sha256"]):
            raise ValueError("Portable weights integrity verification failed")
        raw = json.loads(weights.read_text())
        shapes = {"input.weight": (width, 8, 1), "input.bias": (width,),
                  "head.0.weight": (48, 2 * width + 3), "head.0.bias": (48,),
                  "head.2.weight": (3, 48), "head.2.bias": (3,)}
        for i in range(3):
            shapes.update({f"blocks.{i}.conv.weight": (width, width, 3),
                           f"blocks.{i}.conv.bias": (width,),
                           f"blocks.{i}.norm.weight": (width,),
                           f"blocks.{i}.norm.bias": (width,)})
        if set(raw) != set(shapes):
            raise ValueError("Portable weight names do not match model architecture")
        self.weights = {}
        for name, shape in shapes.items():
            value = np.asarray(raw[name], dtype=np.float64)
            if value.shape != shape or not np.isfinite(value).all():
                raise ValueError(f"Invalid portable weight: {name}")
            value.setflags(write=False)
            self.weights[name] = value

    @staticmethod
    def gelu(x):
        return .5 * x * (1 + erf(x / np.sqrt(2)))

    def predict(self, x, calendar):
        """Batch shape (N,21,8) plus (N,7,3); return normalized ordered quantiles."""
        x = np.asarray(x, dtype=np.float64)
        calendar = np.asarray(calendar, dtype=np.float64)
        if (x.ndim != 3 or x.shape[1:] != (21, 8)
            or calendar.shape != (len(x), 7, 3)
            or not np.isfinite(x).all() or not np.isfinite(calendar).all()):
            raise ValueError("Invalid temporal inference input")
        w = self.weights
        z = x @ w["input.weight"][:, :, 0].T + w["input.bias"]
        for block, dilation in enumerate((1, 2, 4)):
            prefix = f"blocks.{block}."
            kernels = w[prefix + "conv.weight"]
            conv = np.broadcast_to(w[prefix + "conv.bias"], z.shape).copy()
            for k in range(3):
                shift = (2 - k) * dilation
                if shift:
                    conv[:, shift:] += z[:, :-shift] @ kernels[:, :, k].T
                else:
                    conv += z @ kernels[:, :, k].T
            mean = conv.mean(axis=-1, keepdims=True)
            var = ((conv - mean) ** 2).mean(axis=-1, keepdims=True)
            norm = (conv - mean) / np.sqrt(var + 1e-5)
            z = z + self.gelu(norm * w[prefix + "norm.weight"] + w[prefix + "norm.bias"])
        state = np.concatenate((z[:, -1], z.mean(axis=1)), axis=-1)
        expanded = np.broadcast_to(state[:, None, :], (len(x), 7, state.shape[-1]))
        hidden = self.gelu(np.concatenate((expanded, calendar), axis=-1)
                           @ w["head.0.weight"].T + w["head.0.bias"])
        out = hidden @ w["head.2.weight"].T + w["head.2.bias"]
        mid = np.logaddexp(0, out[..., 0])
        return np.stack((mid * expit(out[..., 1]), mid, mid + np.logaddexp(0, out[..., 2])), axis=-1)
