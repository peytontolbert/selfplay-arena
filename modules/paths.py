from __future__ import annotations

from pathlib import Path
from typing import Any, Optional
import os


def _find_repo_root(anchor: Optional[Path] = None) -> Path:
    p = (anchor or Path(__file__)).resolve()
    base = p if p.is_dir() else p.parent
    # Prefer a directory that contains our standalone project's `modules/`
    for d in [base] + list(base.parents):
        try:
            if (d / "modules").is_dir():
                return d
        except Exception:
            continue
    # Fallback to the parent of a local `modules/` directory if we're inside it
    try:
        m = base
        while m.name != "modules":
            m = m.parent
        return m.parent
    except Exception:
        # Last resort: current working directory
        return Path.cwd().resolve()


def get_data_root(cfg: Optional[dict[str, Any]] = None, anchor: Optional[Path] = None) -> Path:
    # Env has highest priority
    v = os.environ.get("SELFPLAY_DATA_ROOT")
    if v and str(v).strip():
        p = Path(str(v)).expanduser().resolve()
        try:
            p.mkdir(parents=True, exist_ok=True)
        except Exception:
            pass
        return p
    # Config override
    if cfg is not None:
        try:
            v2 = cfg.get("data_root")
            if v2:
                p = Path(str(v2)).expanduser().resolve()
                try:
                    p.mkdir(parents=True, exist_ok=True)
                except Exception:
                    pass
                return p
        except Exception:
            pass
    # Default to project_root/data
    p = (_find_repo_root(anchor) / "data").resolve()
    try:
        p.mkdir(parents=True, exist_ok=True)
    except Exception:
        pass
    return p


def data_path(*parts: str, cfg: Optional[dict[str, Any]] = None, anchor: Optional[Path] = None) -> Path:
    base = get_data_root(cfg=cfg, anchor=anchor)
    try:
        return base.joinpath(*parts)
    except Exception:
        # Safe fallback to manual join
        p = base
        for s in parts:
            p = p / str(s)
        return p



def get_models_root(cfg: Optional[dict[str, Any]] = None, anchor: Optional[Path] = None) -> Path:
    # Env override has highest priority
    v = os.environ.get("SELFPLAY_MODELS_DIR")
    if v and str(v).strip():
        p = Path(str(v)).expanduser().resolve()
        try:
            p.mkdir(parents=True, exist_ok=True)
        except Exception:
            pass
        return p
    # Config override
    if cfg is not None:
        try:
            v2 = cfg.get("models_root")
            if v2:
                p = Path(str(v2)).expanduser().resolve()
                try:
                    p.mkdir(parents=True, exist_ok=True)
                except Exception:
                    pass
                return p
        except Exception:
            pass
    # Default to project_root/models
    p = (_find_repo_root(anchor) / "models").resolve()
    try:
        p.mkdir(parents=True, exist_ok=True)
    except Exception:
        pass
    return p


def models_path(*parts: str, cfg: Optional[dict[str, Any]] = None, anchor: Optional[Path] = None) -> Path:
    base = get_models_root(cfg=cfg, anchor=anchor)
    try:
        return base.joinpath(*parts)
    except Exception:
        p = base
        for s in parts:
            p = p / str(s)
        return p


