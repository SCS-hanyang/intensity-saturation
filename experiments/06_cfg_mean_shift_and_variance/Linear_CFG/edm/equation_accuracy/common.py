from __future__ import annotations

import hashlib
import json
import os
import re
from pathlib import Path
from typing import Any, Iterable

import numpy as np
import torch


STATS_ROOT = Path("/path/to/outputs/Covariance_ImageNetGenerated")
EXPERIMENT_ROOT = Path("/path/to/workspace/Linear_CFG/edm/equation_accuracy")
RESULTS_ROOT = EXPERIMENT_ROOT / "results"

DENSE_WEIGHTS = (1.0, 2.0, 2.5, 3.0, 3.5, 5.0, 8.0, 10.0)
CHECKPOINTS = ("sigma_low", "final")
CHECKPOINT_SIGMAS = {"sigma_low": 8.281582220194846, "final": 0.0}
SIGMA_T = 80.0
CLASS_RE = re.compile(r"^class_(\d+)$")


def format_weight(weight: float) -> str:
    return f"w{weight:g}"


def sample_path(stats_root: Path, class_id: int, weight: float, checkpoint: str) -> Path:
    filename = "xt_sigma_low.npy" if checkpoint == "sigma_low" else "final.npy"
    return stats_root / f"class_{class_id}" / "cfg_samples" / "cfg" / format_weight(weight) / filename


def discover_dense_classes(stats_root: Path, weights: Iterable[float] = DENSE_WEIGHTS) -> list[int]:
    weights = tuple(float(x) for x in weights)
    classes: list[int] = []
    for child in stats_root.iterdir():
        match = CLASS_RE.match(child.name)
        if match is None:
            continue
        class_id = int(match.group(1))
        if not (child / "mean.pt").is_file() or not (child / "covariance.pt").is_file():
            continue
        if all(sample_path(stats_root, class_id, w, "sigma_low").is_file() and
               sample_path(stats_root, class_id, w, "final").is_file() for w in weights):
            classes.append(class_id)
    return sorted(classes)


def torch_load(path: Path) -> Any:
    try:
        return torch.load(path, map_location="cpu", weights_only=False)
    except TypeError:
        return torch.load(path, map_location="cpu")


def load_mean(path: Path) -> torch.Tensor:
    value = torch_load(path)
    if isinstance(value, dict):
        tensors = [x for x in value.values() if isinstance(x, torch.Tensor)]
        if len(tensors) != 1:
            raise TypeError(f"cannot identify mean tensor in {path}")
        value = tensors[0]
    if not isinstance(value, torch.Tensor):
        raise TypeError(f"mean must be a tensor: {path}")
    return value.reshape(-1).float().contiguous()


def load_svd(path: Path) -> tuple[torch.Tensor, torch.Tensor]:
    value = torch_load(path)
    if not isinstance(value, (tuple, list)) or len(value) != 3:
        raise TypeError(f"covariance must contain (U,S,Vh): {path}")
    U, S, Vh = value
    if not all(isinstance(x, torch.Tensor) for x in (U, S, Vh)):
        raise TypeError(f"covariance factors must be tensors: {path}")
    if U.ndim != 2 or S.ndim != 1 or U.shape[1] != S.numel():
        raise ValueError(f"unexpected covariance factor shapes: {path}")
    del Vh, value
    return U.float().contiguous(), S.float().clamp_min_(0).contiguous()


def normalized_columns(U: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    norms = torch.linalg.vector_norm(U, dim=0)
    eps = torch.finfo(U.dtype).eps
    return U / norms.clamp_min(eps).unsqueeze(0), norms


def log_h(lambda_c: np.ndarray, lambda_uc: np.ndarray, sigma: float) -> np.ndarray:
    lc = np.asarray(lambda_c, dtype=np.float64)
    lu = np.asarray(lambda_uc, dtype=np.float64)
    tiny = np.finfo(np.float64).tiny
    lc = np.maximum(lc, tiny)
    lu = np.maximum(lu, tiny)
    s2 = float(sigma) ** 2
    return (
        np.log(lu + SIGMA_T**2)
        - np.log(lc + SIGMA_T**2)
        + np.log(lc + s2)
        - np.log(lu + s2)
    )


def jsonable(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(k): jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [jsonable(x) for x in value]
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, torch.Tensor):
        return value.detach().cpu().tolist()
    return value


def atomic_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(f".{path.name}.tmp")
    temp.write_text(json.dumps(jsonable(value), indent=2, sort_keys=True) + "\n", encoding="utf-8")
    os.replace(temp, path)


def sha256_files(paths: Iterable[Path]) -> str:
    digest = hashlib.sha256()
    for path in paths:
        digest.update(path.name.encode("utf-8"))
        digest.update(path.read_bytes())
    return digest.hexdigest()

