"""Shared utilities of the TorryFuse code (paths, configuration, seeding, image caching, model construction).

Every script imports this module so that paths, class order, image caching and model construction are defined in
exactly one place.

Locations (all can be overridden with environment variables):
  * repository root      ROOT              directory that contains common/, configs/, ...
  * configuration        FFR_CONFIG        default <ROOT>/configs/experiment_config.yaml
  * raw data root        FFR_DATA_ROOT     default: data.data_root of the configuration (relative to ROOT)
  * working directory    FFR_WORKDIR       default <ROOT>/outputs; every derived file (cache, dataset_analysis, results,
                                           checkpoints, logs, figures, tables) is written below it
  * cleaned images       FFR_CLEAN_ROOT    default <WORK>/cleaned_fullres (output of preprocessing/bg_white_fullres.py)
"""
from __future__ import annotations

import hashlib
import json
import os
import platform
import random
import sys
from pathlib import Path

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[1]
CONFIG_PATH = Path(os.environ.get("FFR_CONFIG", ROOT / "configs" / "experiment_config.yaml"))
WORK = Path(os.environ.get("FFR_WORKDIR", ROOT / "outputs"))
CLEAN_ROOT = Path(os.environ.get("FFR_CLEAN_ROOT", WORK / "cleaned_fullres"))

# Image set (environment variable FFR_DATASET): tam_boy (whole fish, default), goz (eye close-ups), solungac_bg (gill
# close-ups; only the paper / table background is whitened, see preprocessing/gill_bg_white.py). The identifiers are the
# original (Turkish) dataset names: tam_boy = whole fish, goz = eye, solungac = gill. The three are independent
# datasets (no fish linkage). For goz / solungac_bg every data-derived path (cache, results, checkpoints, logs,
# dataset_analysis) lives under <WORK>/datasets/<name>/, so all scripts run unchanged on them.
DATASET = os.environ.get("FFR_DATASET", "tam_boy")
DATASETS = ("tam_boy", "goz", "solungac_bg")
assert DATASET in DATASETS, DATASET
_REDIRECT = {"cache", "results", "checkpoints", "logs", "dataset_analysis"}


def data_root(cfg: dict) -> Path:
    r = Path(os.environ.get("FFR_DATA_ROOT", cfg["data"]["data_root"]))
    return r if r.is_absolute() else ROOT / r


def image_dir(cfg: dict, name: str = DATASET) -> Path:
    """Folder with the class sub-folders (<class>/<file>.jpg) of an image set."""
    return data_root(cfg) / cfg["data"]["image_dirs"][name]


def load_config(path: Path | str = CONFIG_PATH) -> dict:
    with open(path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    cfg["data"]["root"] = str(image_dir(cfg, DATASET))
    cfg["data"]["torrymeter_source"] = str(data_root(cfg) / cfg["data"]["torrymeter_dirs"][DATASET])
    return cfg


def dataset_dir(name: str) -> Path:
    """Working directory of an image set (tam_boy: WORK itself, others: WORK/datasets/<name>)."""
    return WORK if name == "tam_boy" else WORK / "datasets" / name


def p(rel: str | Path) -> Path:
    """Resolve a working-directory-relative path (data-derived folders are per dataset, see DATASET)."""
    rel = Path(rel)
    if rel.is_absolute():
        return rel
    if DATASET != "tam_boy" and rel.parts and rel.parts[0] in _REDIRECT:
        return WORK / "datasets" / DATASET / rel
    return WORK / rel


def seed_everything(seed: int, deterministic: bool = True) -> None:
    random.seed(seed)
    np.random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    try:
        import torch

        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        if deterministic:
            os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
            torch.backends.cudnn.deterministic = True
            torch.backends.cudnn.benchmark = False
            torch.use_deterministic_algorithms(True, warn_only=True)
    except ImportError:
        pass


# --------------------------------------------------------------------------- #
# Image listing and caching
# --------------------------------------------------------------------------- #
def list_images(cfg: dict) -> "pd.DataFrame":
    import pandas as pd

    root = Path(cfg["data"]["root"])
    rows = []
    for idx, cls in enumerate(cfg["data"]["classes"]):
        for f in sorted((root / cls).iterdir()):
            if f.is_file():
                rows.append({"rel_path": f"{cls}/{f.name}", "filename": f.name,
                             "class_name": cls, "label": idx, "abs_path": str(f)})
    df = pd.DataFrame(rows)
    df["image_id"] = np.arange(len(df))
    return df


def file_sha256(path: str | Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def decode_downscaled(path: str | Path, draft_scale: int = 4):
    """Decode a very large JPEG with deterministic DCT-domain downscaling and EXIF orientation."""
    from PIL import Image, ImageOps

    Image.MAX_IMAGE_PIXELS = None
    im = Image.open(path)
    full_size = im.size
    fmt = im.format
    im.draft("RGB", (max(1, im.size[0] // draft_scale), max(1, im.size[1] // draft_scale)))
    im = ImageOps.exif_transpose(im).convert("RGB")
    return im, full_size, fmt


def cache_paths(cfg: dict, rel_path: str) -> tuple[Path, Path]:
    key = hashlib.sha1(rel_path.encode("utf-8")).hexdigest()[:16]
    cdir = p(cfg["data"]["cache_dir"])
    s = cfg["data"]["input_size"]
    return cdir / f"in{s}" / f"{key}.png", cdir / "medium" / f"{key}.jpg"


def load_input_array(cfg: dict, rel_path: str) -> np.ndarray:
    from PIL import Image

    small, _ = cache_paths(cfg, rel_path)
    return np.asarray(Image.open(small).convert("RGB"))


def load_medium(cfg: dict, rel_path: str):
    from PIL import Image

    _, med = cache_paths(cfg, rel_path)
    return Image.open(med).convert("RGB")


# --------------------------------------------------------------------------- #
# Models
# --------------------------------------------------------------------------- #
def model_specs(cfg: dict) -> list[dict]:
    return cfg["models"]


def spec_by_key(cfg: dict, key: str) -> dict:
    for m in cfg["models"]:
        if m["key"] == key:
            return m
    raise KeyError(key)


def build_model(spec: dict, num_classes: int, pretrained: bool = True, img_size: int | None = None):
    import timm

    kw = {"img_size": img_size} if spec.get("img_size") and img_size else {}
    return timm.create_model(spec["timm"], pretrained=pretrained, num_classes=num_classes, **kw)


def norm_stats(model) -> tuple[tuple, tuple]:
    cfg = getattr(model, "pretrained_cfg", None) or {}
    return tuple(cfg.get("mean", (0.485, 0.456, 0.406))), tuple(cfg.get("std", (0.229, 0.224, 0.225)))


def hardware_info() -> dict:
    info = {"python": sys.version.split()[0], "platform": platform.platform(),
            "processor": platform.processor()}
    try:
        import torch, timm, sklearn

        info.update({"torch": torch.__version__, "timm": timm.__version__,
                     "sklearn": sklearn.__version__, "cuda_available": torch.cuda.is_available(),
                     "cuda": torch.version.cuda, "cudnn": torch.backends.cudnn.version()})
        if torch.cuda.is_available():
            pr = torch.cuda.get_device_properties(0)
            info.update({"gpu": pr.name, "gpu_memory_gb": round(pr.total_memory / 1024**3, 2)})
    except ImportError:
        pass
    return info


def write_json(path: Path, obj) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2, ensure_ascii=False, default=str)


def read_json(path: Path):
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)
