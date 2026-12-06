"""Runtime version guard and model loaders for ``myo-sim >= 0.3.0``."""

from __future__ import annotations

import importlib
import importlib.util
import re
import sys
import warnings
from types import ModuleType
from typing import Any

MIN_MYO_SIM_VERSION: tuple[int, int] = (0, 3)


def parse_myo_sim_version(version_str: str) -> tuple[int, int] | None:
    """Extract ``(major, minor)`` integers from a ``myo_sim`` version string."""
    parts = re.findall(r"\d+", version_str)
    if len(parts) < 2:
        return None
    return int(parts[0]), int(parts[1])


def check_myo_sim_module(module: Any) -> Any:
    """Validate that ``module`` satisfies ``myo-sim >= 0.3.0``."""
    ver = str(getattr(module, "__version__", ""))
    parsed = parse_myo_sim_version(ver)
    if parsed == (0, 0) and "unknown" in ver:
        has_v03 = (
            importlib.util.find_spec("myo_sim.compliant") is not None
            and importlib.util.find_spec("myo_sim.physics.gh_kinematics") is not None
        )
        if has_v03:
            return module
    if parsed is None or parsed < MIN_MYO_SIM_VERSION:
        raise RuntimeError(
            f"embodied-human only supports myo-sim >= 0.3.0, got {ver!r}"
        )
    return module


def require_myo_sim() -> ModuleType:
    """Import ``myo_sim`` and enforce ``>= 0.3.0``."""
    module = importlib.import_module("myo_sim")
    check_myo_sim_module(module)
    return module


def ensure_supported_myo_sim_if_loaded() -> None:
    """Reject unsupported ``myo_sim`` versions whenever ``myo_sim`` is loaded."""
    loaded = sys.modules.get("myo_sim")
    if loaded is not None:
        check_myo_sim_module(loaded)


def load_myo_sim_model(name: str, **kwargs: Any) -> Any:
    """Load a compiled ``myo_sim >= 0.3.0`` ``MjModel`` by registry name."""
    myo_sim = require_myo_sim()
    with warnings.catch_warnings():
        warnings.filterwarnings(
            "ignore",
            message="Attaching a spec with an empty prefix.*",
            category=UserWarning,
        )
        return myo_sim.load_model(name, **kwargs)


def load_myo_sim(name: str, **kwargs: Any) -> tuple[Any, Any]:
    """Load a ``(MjModel, MjData)`` pair from ``myo_sim >= 0.3.0``."""
    myo_sim = require_myo_sim()
    with warnings.catch_warnings():
        warnings.filterwarnings(
            "ignore",
            message="Attaching a spec with an empty prefix.*",
            category=UserWarning,
        )
        loaded: tuple[Any, Any] = myo_sim.load(name, **kwargs)
        return loaded
