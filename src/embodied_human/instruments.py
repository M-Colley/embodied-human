"""Psychometric sickness, usability, and UX scales and balanced counterbalancing.

Implements published scoring equations for the Simulator Sickness Questionnaire
(SSQ; Kennedy et al., 1993), Fast Motion Sickness Scale (FMS; Keshavarz and
Hecht, 2011), Visually Induced Motion Sickness Susceptibility screening
(VIMSSQ; Keshavarz et al., 2023), System Usability Scale (SUS; Brooke, 1996),
Short User Experience Questionnaire (UEQ-S; Schrepp et al., 2017), and Williams
(1949) balanced Latin squares for repeated-measures study designs.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import ClassVar

import numpy as np
from numpy.typing import NDArray

from .core import Parameters, Source

SSQ_ITEMS: tuple[str, ...] = (
    "general_discomfort",
    "fatigue",
    "headache",
    "eyestrain",
    "difficulty_focusing",
    "increased_salivation",
    "sweating",
    "nausea",
    "difficulty_concentrating",
    "fullness_of_head",
    "blurred_vision",
    "dizziness_eyes_open",
    "dizziness_eyes_closed",
    "vertigo",
    "stomach_awareness",
    "burping",
)

_NAUSEA_ITEMS: frozenset[str] = frozenset(
    {
        "general_discomfort",
        "increased_salivation",
        "sweating",
        "nausea",
        "difficulty_concentrating",
        "stomach_awareness",
        "burping",
    }
)
_OCULOMOTOR_ITEMS: frozenset[str] = frozenset(
    {
        "general_discomfort",
        "fatigue",
        "headache",
        "eyestrain",
        "difficulty_focusing",
        "difficulty_concentrating",
        "blurred_vision",
    }
)
_DISORIENTATION_ITEMS: frozenset[str] = frozenset(
    {
        "difficulty_focusing",
        "nausea",
        "fullness_of_head",
        "blurred_vision",
        "dizziness_eyes_open",
        "dizziness_eyes_closed",
        "vertigo",
    }
)

_KENNEDY_1993 = Source(
    "Kennedy, Lane, Berbaum & Lilienthal (1993), Table 4",
    "https://doi.org/10.1207/s15327108ijap0303_3",
    "measured",
    "16 symptoms rated 0..3; weights N=9.54, O=7.58, D=13.92, TS=3.74",
)


def _real(value: float | int, name: str) -> float:
    if isinstance(value, bool):
        raise TypeError(f"{name} must be a real number")
    out = float(value)
    if not math.isfinite(out):
        raise ValueError(f"{name} must be finite")
    return out


@dataclass(frozen=True)
class SSQScore:
    """Weighted Simulator Sickness Questionnaire subscale and total scores."""

    nausea: float
    oculomotor: float
    disorientation: float
    total: float

    def delta_from(self, baseline: SSQScore) -> SSQScore:
        """Compute post-minus-pre change relative to ``baseline``."""
        return SSQScore(
            nausea=self.nausea - baseline.nausea,
            oculomotor=self.oculomotor - baseline.oculomotor,
            disorientation=self.disorientation - baseline.disorientation,
            total=self.total - baseline.total,
        )


def score_ssq(ratings: Sequence[float | int] | Mapping[str, float | int]) -> SSQScore:
    """Score the 16-item SSQ (each symptom rated in ``[0, 3]``)."""
    values: dict[str, float] = {}
    if isinstance(ratings, Mapping):
        unknown = set(ratings) - set(SSQ_ITEMS)
        if unknown:
            raise ValueError(f"Unknown SSQ items: {sorted(unknown)}")
        for item in SSQ_ITEMS:
            v = _real(ratings.get(item, 0.0), item)
            if not 0.0 <= v <= 3.0:
                raise ValueError(f"SSQ rating {item!r} must be in [0, 3], got {v}")
            values[item] = v
    else:
        if len(ratings) != len(SSQ_ITEMS):
            raise ValueError(f"SSQ requires 16 ratings, got {len(ratings)}")
        for item, raw in zip(SSQ_ITEMS, ratings, strict=True):
            v = _real(raw, item)
            if not 0.0 <= v <= 3.0:
                raise ValueError(f"SSQ rating {item!r} must be in [0, 3], got {v}")
            values[item] = v

    n_raw = sum(values[k] for k in _NAUSEA_ITEMS)
    o_raw = sum(values[k] for k in _OCULOMOTOR_ITEMS)
    d_raw = sum(values[k] for k in _DISORIENTATION_ITEMS)
    return SSQScore(
        nausea=9.54 * n_raw,
        oculomotor=7.58 * o_raw,
        disorientation=13.92 * d_raw,
        total=3.74 * (n_raw + o_raw + d_raw),
    )


@dataclass(frozen=True)
class FMSParameters(Parameters):
    """Fast Motion Sickness (0-20) mapping and abort parameters."""

    half_msi: float = 15.0
    exponent: float = 1.15
    abort_threshold: float = 15.0

    SOURCES: ClassVar = {
        "half_msi": Source(
            "Keshavarz & Hecht (2011)",
            "https://doi.org/10.1177/0018720811403736",
            "assumed",
            "MSI (%) corresponding to mid-scale FMS = 10 on the 0..20 verbal scale",
        ),
        "exponent": Source(
            "Keshavarz & Hecht (2011)",
            "https://doi.org/10.1177/0018720811403736",
            "assumed",
            "Hill slope linking vestibular MSI incidence to 0..20 verbal severity",
        ),
        "abort_threshold": Source(
            "Keshavarz & Hecht (2011)",
            "https://doi.org/10.1177/0018720811403736",
            "assumed",
            "Ethical session stop criterion on the 0..20 FMS scale",
        ),
    }


@dataclass(frozen=True)
class FMSProbe:
    """Single periodic Fast Motion Sickness probe outcome."""

    time_s: float
    msi_percent: float
    fms_continuous: float
    fms_rating: int
    should_abort: bool


def msi_to_fms(
    msi_percent: float | NDArray[np.float64],
    *,
    susceptibility: float = 1.0,
    params: FMSParameters = FMSParameters(),
) -> NDArray[np.float64]:
    """Map vestibular Motion Sickness Incidence (%) to continuous FMS ``[0, 20]``."""
    susc = _real(susceptibility, "susceptibility")
    if susc <= 0.0:
        raise ValueError("susceptibility must be positive")
    if params.half_msi <= 0.0 or params.exponent <= 0.0:
        raise ValueError("half_msi and exponent must be positive")
    arr = np.asarray(msi_percent, dtype=np.float64)
    if not np.all(np.isfinite(arr)) or np.any(arr < 0.0):
        raise ValueError("msi_percent must be finite and non-negative")
    scaled = np.power((arr * susc) / params.half_msi, params.exponent)
    return 20.0 * scaled / (1.0 + scaled)


def probe_fms(
    time_s: float,
    msi_percent: float,
    *,
    susceptibility: float = 1.0,
    params: FMSParameters = FMSParameters(),
) -> FMSProbe:
    """Evaluate a discrete verbal FMS probe (0..20) and ethical abort threshold."""
    t = _real(time_s, "time_s")
    msi = _real(msi_percent, "msi_percent")
    cont = float(
        msi_to_fms(np.array(msi), susceptibility=susceptibility, params=params)
    )
    rating = int(min(20, max(0, round(cont))))
    return FMSProbe(
        time_s=t,
        msi_percent=msi,
        fms_continuous=cont,
        fms_rating=rating,
        should_abort=bool(
            cont >= params.abort_threshold or rating >= params.abort_threshold
        ),
    )


def screen_vimssq(
    score: float,
    *,
    cutoff: float = 50.0,
    max_scale: float = 165.0,
) -> tuple[bool, float]:
    """Screen a VIMSSQ score and return ``(eligible, susceptibility_multiplier)``.

    Args:
        score: Participant VIMSSQ total score in ``[0, max_scale]``.
        cutoff: Maximum eligible score (default ``50.0`` on the 165-point scale).
        max_scale: Scale ceiling (``165.0`` full VIMSSQ or ``18.0`` VIMSSQ-short).

    Returns:
        Tuple of ``(eligible, susceptibility_multiplier)`` where ``1.0`` corresponds
        to ``0.5 * cutoff``.
    """
    s = _real(score, "score")
    cut = _real(cutoff, "cutoff")
    ceiling = _real(max_scale, "max_scale")
    if ceiling <= 0.0 or not 0.0 < cut <= ceiling:
        raise ValueError("cutoff must lie in (0, max_scale]")
    if not 0.0 <= s <= ceiling:
        raise ValueError(f"VIMSSQ score must lie in [0, {ceiling}], got {s}")
    eligible = s <= cut
    # Map [0, cutoff] around midpoint -> [0.6, 1.4], extending smoothly above cutoff
    multiplier = max(0.25, 0.6 + 0.8 * (s / cut))
    return eligible, float(multiplier)


def score_sus(items: Sequence[float | int]) -> float:
    """Score the 10-item System Usability Scale (1..5 Likert) into ``[0, 100]``."""
    if len(items) != 10:
        raise ValueError(f"SUS requires 10 items, got {len(items)}")
    total = 0.0
    for idx, raw in enumerate(items):
        v = _real(raw, f"sus[{idx}]")
        if not 1.0 <= v <= 5.0:
            raise ValueError(f"SUS item {idx} must lie in [1, 5], got {v}")
        total += (v - 1.0) if (idx % 2 == 0) else (5.0 - v)
    return 2.5 * total


@dataclass(frozen=True)
class UEQSScore:
    """Short User Experience Questionnaire scores in ``[-3, 3]``."""

    pragmatic: float
    hedonic: float
    overall: float


def score_ueq_s(items: Sequence[float | int]) -> UEQSScore:
    """Score the 8-item UEQ-S (``[-3, 3]``, items 0..3 pragmatic, 4..7 hedonic)."""
    if len(items) != 8:
        raise ValueError(f"UEQ-S requires 8 items, got {len(items)}")
    vals = []
    for idx, raw in enumerate(items):
        v = _real(raw, f"ueq_s[{idx}]")
        if not -3.0 <= v <= 3.0:
            raise ValueError(f"UEQ-S item {idx} must lie in [-3, 3], got {v}")
        vals.append(v)
    prag = sum(vals[:4]) / 4.0
    hed = sum(vals[4:]) / 4.0
    return UEQSScore(pragmatic=prag, hedonic=hed, overall=0.5 * (prag + hed))


def williams_latin_square(n_conditions: int) -> NDArray[np.int64]:
    """Generate a Williams (1949) balanced Latin square for ``n_conditions``.

    Returns an ``(n, n)`` array when ``n`` is even and ``(2n, n)`` when ``n`` is odd,
    with condition indices ``0 .. n - 1`` balanced for both position and first-order
    carryover effects.
    """
    if isinstance(n_conditions, bool) or not isinstance(n_conditions, int):
        raise TypeError("n_conditions must be an integer")
    if n_conditions < 1:
        raise ValueError("n_conditions must be >= 1")
    if n_conditions == 1:
        return np.zeros((1, 1), dtype=np.int64)

    n = n_conditions
    first_row = [0]
    for k in range(1, n):
        if k % 2 == 1:
            first_row.append((k + 1) // 2)
        else:
            first_row.append(n - (k // 2))
    base = np.array(
        [[(val + r) % n for val in first_row] for r in range(n)],
        dtype=np.int64,
    )
    if n % 2 == 0:
        return base
    mirrored = base[:, ::-1]
    return np.vstack((base, mirrored))
