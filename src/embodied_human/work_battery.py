"""Seed-synchronized continuous cognitive-motor work battery and wire schema.

Provides an OpenMATB-inspired multi-block evaluation battery interleaving text
comprehension, structured data entry, and 3D Fitts/FFitts spatial pointing with
scheduled Fast Motion Sickness (FMS) safety probes, ethical abort gating, JSON
wire serialization for dual-runtime synchronization (Python/MuJoCo and Unity
XR), ISO 9241-411 effective throughput, and block-wise degradation slopes.
"""

from __future__ import annotations

import hashlib
import json
import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Literal

import numpy as np

WIRE_SCHEMA_VERSION = "embodied_human.work_battery.v1"

WorkTaskKind = Literal["text_comprehension", "data_entry", "spatial_pointing"]
_VALID_KINDS: frozenset[str] = frozenset(
    {"text_comprehension", "data_entry", "spatial_pointing"}
)

_SYSTEM_DOMAINS: tuple[str, ...] = (
    "Hydraulic Loop",
    "Thermal Bus",
    "Power Inverter",
    "Optical Relay",
    "Coolant Manifold",
    "Actuator Bank",
)
_STATUS_MODES: tuple[str, ...] = (
    "nominal standby",
    "active balancing",
    "auxiliary bypass",
    "reduced load",
)
_FIELD_LABELS: tuple[str, ...] = (
    "Dispatch Code",
    "Batch Identifier",
    "Telemetry Token",
    "Routing Checksum",
    "Calibration Tag",
    "Inventory Lot",
)
_CODE_ALPHABET = "ABCDEFGHJKLMNPQRSTUVWXYZ23456789"


def _finite_pos(value: float, name: str) -> float:
    if (
        isinstance(value, bool)
        or not math.isfinite(float(value))
        or float(value) <= 0.0
    ):
        raise ValueError(f"{name} must be finite and positive")
    return float(value)


def _finite_nonneg(value: float, name: str) -> float:
    if isinstance(value, bool) or not math.isfinite(float(value)) or float(value) < 0.0:
        raise ValueError(f"{name} must be finite and non-negative")
    return float(value)


def levenshtein_distance(source: str, target: str) -> int:
    """Compute the Wagner-Fischer character edit distance between two strings."""
    if source == target:
        return 0
    if not source:
        return len(target)
    if not target:
        return len(source)
    prev = list(range(len(target) + 1))
    for i, sc in enumerate(source, start=1):
        curr = [i] + [0] * len(target)
        for j, tc in enumerate(target, start=1):
            cost = 0 if sc == tc else 1
            curr[j] = min(prev[j] + 1, curr[j - 1] + 1, prev[j - 1] + cost)
        prev = curr
    return prev[-1]


@dataclass(frozen=True)
class WorkTrialStimulus:
    """Single deterministic trial stimulus shared across simulation and XR clients."""

    trial_id: int
    block_index: int
    scheduled_onset_s: float
    kind: WorkTaskKind
    index_of_difficulty_bits: float
    passage_text: str = ""
    question_text: str = ""
    choices: tuple[str, ...] = ()
    correct_choice_index: int = 0
    field_label: str = ""
    target_string: str = ""
    origin_flu_m: tuple[float, float, float] = (0.0, 0.0, 0.0)
    target_flu_m: tuple[float, float, float] = (0.0, 0.0, 0.0)
    amplitude_m: float = 0.0
    target_width_m: float = 0.0
    effective_depth_m: float = 0.0

    def __post_init__(self) -> None:
        if self.trial_id < 0 or self.block_index < 0:
            raise ValueError("trial_id and block_index must be non-negative")
        _finite_nonneg(self.scheduled_onset_s, "scheduled_onset_s")
        if self.kind not in _VALID_KINDS:
            raise ValueError(f"Unknown WorkTaskKind {self.kind!r}")
        _finite_pos(self.index_of_difficulty_bits, "index_of_difficulty_bits")
        if self.kind == "text_comprehension":
            if len(self.choices) < 2 or not (
                0 <= self.correct_choice_index < len(self.choices)
            ):
                msg = "text_comprehension requires >=2 choices and valid index"
                raise ValueError(msg)
        elif self.kind == "data_entry":
            if not self.target_string:
                raise ValueError("data_entry requires non-empty target_string")
        elif self.kind == "spatial_pointing":
            _finite_pos(self.amplitude_m, "amplitude_m")
            _finite_pos(self.target_width_m, "target_width_m")
            _finite_pos(self.effective_depth_m, "effective_depth_m")

    def to_wire_dict(self) -> dict[str, Any]:
        """Serialize to a lossless JSON-compatible wire dictionary."""
        return {
            "schema": WIRE_SCHEMA_VERSION,
            "trial_id": self.trial_id,
            "block_index": self.block_index,
            "scheduled_onset_s": float(self.scheduled_onset_s),
            "kind": self.kind,
            "index_of_difficulty_bits": float(self.index_of_difficulty_bits),
            "passage_text": self.passage_text,
            "question_text": self.question_text,
            "choices": list(self.choices),
            "correct_choice_index": self.correct_choice_index,
            "field_label": self.field_label,
            "target_string": self.target_string,
            "origin_flu_m": [float(v) for v in self.origin_flu_m],
            "target_flu_m": [float(v) for v in self.target_flu_m],
            "amplitude_m": float(self.amplitude_m),
            "target_width_m": float(self.target_width_m),
            "effective_depth_m": float(self.effective_depth_m),
        }

    @classmethod
    def from_wire_dict(cls, payload: Mapping[str, Any]) -> WorkTrialStimulus:
        """Deserialize from a JSON wire dictionary."""
        schema = payload.get("schema", WIRE_SCHEMA_VERSION)
        if schema != WIRE_SCHEMA_VERSION:
            raise ValueError(f"Unsupported wire schema {schema!r}")
        raw_origin = payload.get("origin_flu_m", [0.0, 0.0, 0.0])
        raw_target = payload.get("target_flu_m", [0.0, 0.0, 0.0])
        if len(raw_origin) != 3 or len(raw_target) != 3:
            raise ValueError("origin_flu_m and target_flu_m must have length 3")
        kind_str = str(payload["kind"])
        if kind_str not in _VALID_KINDS:
            raise ValueError(f"Unknown WorkTaskKind {kind_str!r}")
        kind_lit: WorkTaskKind = kind_str  # type: ignore[assignment]
        return cls(
            trial_id=int(payload["trial_id"]),
            block_index=int(payload["block_index"]),
            scheduled_onset_s=float(payload["scheduled_onset_s"]),
            kind=kind_lit,
            index_of_difficulty_bits=float(payload["index_of_difficulty_bits"]),
            passage_text=str(payload.get("passage_text", "")),
            question_text=str(payload.get("question_text", "")),
            choices=tuple(str(c) for c in payload.get("choices", ())),
            correct_choice_index=int(payload.get("correct_choice_index", 0)),
            field_label=str(payload.get("field_label", "")),
            target_string=str(payload.get("target_string", "")),
            origin_flu_m=(
                float(raw_origin[0]),
                float(raw_origin[1]),
                float(raw_origin[2]),
            ),
            target_flu_m=(
                float(raw_target[0]),
                float(raw_target[1]),
                float(raw_target[2]),
            ),
            amplitude_m=float(payload.get("amplitude_m", 0.0)),
            target_width_m=float(payload.get("target_width_m", 0.0)),
            effective_depth_m=float(payload.get("effective_depth_m", 0.0)),
        )

    def to_wire_json(self) -> str:
        """Encode stimulus as canonical compact UTF-8 JSON string."""
        return json.dumps(self.to_wire_dict(), sort_keys=True, separators=(",", ":"))

    @classmethod
    def from_wire_json(cls, raw_json: str) -> WorkTrialStimulus:
        """Decode stimulus from a wire JSON string."""
        return cls.from_wire_dict(json.loads(raw_json))


@dataclass(frozen=True)
class WorkTrialOutcome:
    """Recorded response latency and accuracy for one completed trial."""

    trial_id: int
    block_index: int
    kind: WorkTaskKind
    onset_s: float
    completion_time_s: float
    correct: bool
    index_of_difficulty_bits: float
    endpoint_error_m: float = 0.0
    edit_distance: int = 0
    target_length: int = 0

    def __post_init__(self) -> None:
        _finite_nonneg(self.onset_s, "onset_s")
        _finite_pos(self.completion_time_s, "completion_time_s")
        _finite_pos(self.index_of_difficulty_bits, "index_of_difficulty_bits")
        _finite_nonneg(self.endpoint_error_m, "endpoint_error_m")
        if self.edit_distance < 0 or self.target_length < 0:
            raise ValueError("edit_distance and target_length must be non-negative")

    def to_wire_dict(self) -> dict[str, Any]:
        """Serialize trial outcome to a lossless wire dictionary."""
        return {
            "schema": WIRE_SCHEMA_VERSION,
            "trial_id": self.trial_id,
            "block_index": self.block_index,
            "kind": self.kind,
            "onset_s": float(self.onset_s),
            "completion_time_s": float(self.completion_time_s),
            "correct": self.correct,
            "index_of_difficulty_bits": float(self.index_of_difficulty_bits),
            "endpoint_error_m": float(self.endpoint_error_m),
            "edit_distance": self.edit_distance,
            "target_length": self.target_length,
        }

    @classmethod
    def from_wire_dict(cls, payload: Mapping[str, Any]) -> WorkTrialOutcome:
        """Deserialize trial outcome from a wire dictionary."""
        kind_str = str(payload["kind"])
        if kind_str not in _VALID_KINDS:
            raise ValueError(f"Unknown WorkTaskKind {kind_str!r}")
        kind_lit: WorkTaskKind = kind_str  # type: ignore[assignment]
        return cls(
            trial_id=int(payload["trial_id"]),
            block_index=int(payload["block_index"]),
            kind=kind_lit,
            onset_s=float(payload["onset_s"]),
            completion_time_s=float(payload["completion_time_s"]),
            correct=bool(payload["correct"]),
            index_of_difficulty_bits=float(payload["index_of_difficulty_bits"]),
            endpoint_error_m=float(payload.get("endpoint_error_m", 0.0)),
            edit_distance=int(payload.get("edit_distance", 0)),
            target_length=int(payload.get("target_length", 0)),
        )


def grade_trial_response(
    stimulus: WorkTrialStimulus,
    *,
    onset_s: float,
    completion_time_s: float,
    choice_index: int | None = None,
    entered_text: str | None = None,
    endpoint_flu_m: Sequence[float] | None = None,
) -> WorkTrialOutcome:
    """Grade a participant or simulated-agent trial response deterministically."""
    if stimulus.kind == "text_comprehension":
        if choice_index is None:
            raise ValueError("choice_index is required for text_comprehension")
        correct = int(choice_index) == stimulus.correct_choice_index
        return WorkTrialOutcome(
            trial_id=stimulus.trial_id,
            block_index=stimulus.block_index,
            kind=stimulus.kind,
            onset_s=onset_s,
            completion_time_s=completion_time_s,
            correct=correct,
            index_of_difficulty_bits=stimulus.index_of_difficulty_bits,
        )

    if stimulus.kind == "data_entry":
        if entered_text is None:
            raise ValueError("entered_text is required for data_entry")
        cleaned = entered_text.strip()
        dist = levenshtein_distance(cleaned, stimulus.target_string)
        return WorkTrialOutcome(
            trial_id=stimulus.trial_id,
            block_index=stimulus.block_index,
            kind=stimulus.kind,
            onset_s=onset_s,
            completion_time_s=completion_time_s,
            correct=(dist == 0),
            index_of_difficulty_bits=stimulus.index_of_difficulty_bits,
            edit_distance=dist,
            target_length=len(stimulus.target_string),
        )

    if endpoint_flu_m is None or len(endpoint_flu_m) != 3:
        raise ValueError("endpoint_flu_m of length 3 is required for spatial_pointing")
    ep = np.asarray(endpoint_flu_m, dtype=np.float64)
    tgt = np.asarray(stimulus.target_flu_m, dtype=np.float64)
    err = float(np.linalg.norm(ep - tgt))
    radius = 0.5 * stimulus.target_width_m
    return WorkTrialOutcome(
        trial_id=stimulus.trial_id,
        block_index=stimulus.block_index,
        kind=stimulus.kind,
        onset_s=onset_s,
        completion_time_s=completion_time_s,
        correct=(err <= radius),
        index_of_difficulty_bits=stimulus.index_of_difficulty_bits,
        endpoint_error_m=err,
    )


@dataclass(frozen=True)
class FmsProbeRecord:
    """Scheduled Fast Motion Sickness (0-20) check and abort decision."""

    probe_index: int
    scheduled_time_s: float
    recorded_time_s: float
    fms_rating: int
    msi_percent: float | None = None
    triggered_abort: bool = False

    def __post_init__(self) -> None:
        if self.probe_index < 0:
            raise ValueError("probe_index must be non-negative")
        _finite_nonneg(self.scheduled_time_s, "scheduled_time_s")
        _finite_nonneg(self.recorded_time_s, "recorded_time_s")
        if isinstance(self.fms_rating, bool) or not 0 <= int(self.fms_rating) <= 20:
            raise ValueError("fms_rating must be an integer in [0, 20]")
        if self.msi_percent is not None:
            _finite_nonneg(self.msi_percent, "msi_percent")

    def to_wire_dict(self) -> dict[str, Any]:
        """Serialize FMS probe record to a JSON dictionary."""
        return {
            "schema": WIRE_SCHEMA_VERSION,
            "probe_index": self.probe_index,
            "scheduled_time_s": round(self.scheduled_time_s, 6),
            "recorded_time_s": round(self.recorded_time_s, 6),
            "fms_rating": self.fms_rating,
            "msi_percent": (
                None if self.msi_percent is None else round(self.msi_percent, 6)
            ),
            "triggered_abort": self.triggered_abort,
        }

    @classmethod
    def from_wire_dict(cls, payload: Mapping[str, Any]) -> FmsProbeRecord:
        """Deserialize FMS probe record from a JSON dictionary."""
        raw_msi = payload.get("msi_percent")
        return cls(
            probe_index=int(payload["probe_index"]),
            scheduled_time_s=float(payload["scheduled_time_s"]),
            recorded_time_s=float(payload["recorded_time_s"]),
            fms_rating=int(payload["fms_rating"]),
            msi_percent=None if raw_msi is None else float(raw_msi),
            triggered_abort=bool(payload.get("triggered_abort", False)),
        )


@dataclass(frozen=True)
class BlockDegradationSummary:
    """Per-block speed, accuracy, character error rate, and Fitts throughput."""

    block_index: int
    start_time_s: float
    end_time_s: float
    n_trials: int
    mean_completion_time_s: float
    error_rate: float
    text_accuracy: float
    data_entry_cer: float
    pointing_throughput_bps: float
    effective_pointing_throughput_bps: float


@dataclass(frozen=True)
class WorkBatteryReport:
    """Session-wide block trajectories, FMS probes, abort state, and OLS slopes."""

    blocks: tuple[BlockDegradationSummary, ...]
    fms_probes: tuple[FmsProbeRecord, ...]
    aborted: bool
    abort_reason: str | None
    abort_time_s: float | None
    completion_time_slope_s_per_min: float
    error_rate_slope_per_min: float
    pointing_throughput_slope_bps_per_min: float
    protocol_digest_sha256: str


def _linear_slope(xs: Sequence[float], ys: Sequence[float]) -> float:
    if len(xs) < 2:
        return 0.0
    x_arr = np.asarray(xs, dtype=np.float64)
    y_arr = np.asarray(ys, dtype=np.float64)
    x_centered = x_arr - float(np.mean(x_arr))
    denom = float(np.dot(x_centered, x_centered))
    if denom <= 1e-12:
        return 0.0
    return float(np.dot(x_centered, y_arr - float(np.mean(y_arr))) / denom)


class ContinuousWorkBattery:
    """Deterministic multi-block continuous work battery with FMS safety gating."""

    def __init__(
        self,
        *,
        duration_s: float = 1800.0,
        block_duration_s: float = 300.0,
        trial_cadence_s: float = 15.0,
        fms_interval_s: float = 600.0,
        fms_abort_threshold: int = 14,
        seed: int = 0,
        enforce_fms_gate: bool = True,
        _precomputed_stimuli: Sequence[WorkTrialStimulus] | None = None,
        _precomputed_probe_times: Sequence[float] | None = None,
    ) -> None:
        self.duration_s = _finite_pos(duration_s, "duration_s")
        self.block_duration_s = _finite_pos(block_duration_s, "block_duration_s")
        self.trial_cadence_s = _finite_pos(trial_cadence_s, "trial_cadence_s")
        self.fms_interval_s = _finite_pos(fms_interval_s, "fms_interval_s")
        if (
            isinstance(fms_abort_threshold, bool)
            or not 1 <= int(fms_abort_threshold) <= 20
        ):
            raise ValueError("fms_abort_threshold must be an integer in [1, 20]")
        self.fms_abort_threshold = int(fms_abort_threshold)
        self.seed = int(seed)
        self.enforce_fms_gate = bool(enforce_fms_gate)

        if _precomputed_stimuli is not None:
            self._stimuli = tuple(_precomputed_stimuli)
        else:
            self._stimuli = self._generate_stimuli()

        if _precomputed_probe_times is not None:
            self._probe_schedule = tuple(float(t) for t in _precomputed_probe_times)
        else:
            n_probes = int(math.floor(self.duration_s / self.fms_interval_s + 1e-9))
            self._probe_schedule = tuple(
                round((k + 1) * self.fms_interval_s, 6) for k in range(n_probes)
            )

        self._cursor = 0
        self._probe_cursor = 0
        self._outcomes: list[WorkTrialOutcome] = []
        self._probes: list[FmsProbeRecord] = []
        self.aborted = False
        self.abort_reason: str | None = None
        self.abort_time_s: float | None = None

    @property
    def stimuli(self) -> tuple[WorkTrialStimulus, ...]:
        """Ordered sequence of all trial stimuli in the session."""
        return self._stimuli

    @property
    def fms_probe_schedule_s(self) -> tuple[float, ...]:
        """Scheduled elapsed timestamps (s) requiring an FMS rating."""
        return self._probe_schedule

    @property
    def outcomes(self) -> tuple[WorkTrialOutcome, ...]:
        """Recorded trial outcomes in chronological completion order."""
        return tuple(self._outcomes)

    @property
    def fms_probes(self) -> tuple[FmsProbeRecord, ...]:
        """Recorded FMS probe checks."""
        return tuple(self._probes)

    def _generate_stimuli(self) -> tuple[WorkTrialStimulus, ...]:
        rng = np.random.default_rng(self.seed)
        n_blocks = max(
            1, int(math.ceil(self.duration_s / self.block_duration_s - 1e-9))
        )
        kinds: tuple[WorkTaskKind, ...] = (
            "text_comprehension",
            "data_entry",
            "spatial_pointing",
        )
        trials: list[WorkTrialStimulus] = []
        trial_id = 0
        t_cursor = 0.0
        prev_target = (0.38, 0.0, 0.05)

        while t_cursor + 1e-9 < self.duration_s:
            b_idx = min(n_blocks - 1, int(t_cursor // self.block_duration_s))
            kind = kinds[trial_id % 3]
            if kind == "text_comprehension":
                domain = _SYSTEM_DOMAINS[int(rng.integers(0, len(_SYSTEM_DOMAINS)))]
                mode_idx = int(rng.integers(0, len(_STATUS_MODES)))
                unit_num = int(rng.integers(10, 99))
                pressure_kpa = int(rng.integers(110, 290))
                correct_mode = _STATUS_MODES[mode_idx]
                passage = (
                    f"{domain} {unit_num} entered {correct_mode} at {pressure_kpa} kPa "
                    f"after thermal trim stabilized."
                )
                question = (
                    f"Which operating state was reported for {domain} {unit_num}?"
                )
                perm = rng.permutation(len(_STATUS_MODES))
                choices = tuple(_STATUS_MODES[int(i)] for i in perm)
                correct_idx = choices.index(correct_mode)
                trials.append(
                    WorkTrialStimulus(
                        trial_id=trial_id,
                        block_index=b_idx,
                        scheduled_onset_s=round(t_cursor, 6),
                        kind=kind,
                        index_of_difficulty_bits=2.6,
                        passage_text=passage,
                        question_text=question,
                        choices=choices,
                        correct_choice_index=correct_idx,
                    )
                )
            elif kind == "data_entry":
                label = _FIELD_LABELS[int(rng.integers(0, len(_FIELD_LABELS)))]
                code_len = int(rng.integers(6, 9))
                chars = [
                    _CODE_ALPHABET[int(rng.integers(0, len(_CODE_ALPHABET)))]
                    for _ in range(code_len)
                ]
                code = f"{''.join(chars[:3])}-{''.join(chars[3:])}"
                id_bits = round(code_len * 0.55, 4)
                trials.append(
                    WorkTrialStimulus(
                        trial_id=trial_id,
                        block_index=b_idx,
                        scheduled_onset_s=round(t_cursor, 6),
                        kind=kind,
                        index_of_difficulty_bits=id_bits,
                        field_label=label,
                        target_string=code,
                    )
                )
            else:
                origin = prev_target
                for _ in range(16):
                    cand = (
                        round(float(rng.uniform(0.32, 0.54)), 6),
                        round(float(rng.uniform(-0.26, 0.26)), 6),
                        round(float(rng.uniform(-0.12, 0.22)), 6),
                    )
                    amp = round(
                        float(
                            np.linalg.norm(
                                np.asarray(cand, dtype=np.float64)
                                - np.asarray(origin, dtype=np.float64)
                            )
                        ),
                        6,
                    )
                    if amp >= 0.12:
                        break
                width = round(float(rng.uniform(0.018, 0.048)), 6)
                depth = round(float(rng.uniform(0.018, 0.040)), 6)
                id_bits = round(math.log2(amp / width + 1.0), 6)
                prev_target = cand
                trials.append(
                    WorkTrialStimulus(
                        trial_id=trial_id,
                        block_index=b_idx,
                        scheduled_onset_s=round(t_cursor, 6),
                        kind=kind,
                        index_of_difficulty_bits=id_bits,
                        origin_flu_m=origin,
                        target_flu_m=cand,
                        amplitude_m=amp,
                        target_width_m=width,
                        effective_depth_m=depth,
                    )
                )
            trial_id += 1
            t_cursor += self.trial_cadence_s

        return tuple(trials)

    def protocol_digest_sha256(self) -> str:
        """Compute canonical SHA-256 over stimuli and FMS schedule for parity checks."""
        canonical = json.dumps(
            {
                "schema": WIRE_SCHEMA_VERSION,
                "duration_s": round(self.duration_s, 6),
                "block_duration_s": round(self.block_duration_s, 6),
                "fms_probe_schedule_s": list(self._probe_schedule),
                "fms_abort_threshold": self.fms_abort_threshold,
                "stimuli": [s.to_wire_dict() for s in self._stimuli],
            },
            sort_keys=True,
            separators=(",", ":"),
        )
        return hashlib.sha256(canonical.encode("utf-8")).hexdigest()

    def export_protocol_manifest(self) -> dict[str, Any]:
        """Export the full 30-minute protocol manifest for Unity XR synchronization."""
        return {
            "schema": WIRE_SCHEMA_VERSION,
            "seed": self.seed,
            "duration_s": round(self.duration_s, 6),
            "block_duration_s": round(self.block_duration_s, 6),
            "trial_cadence_s": round(self.trial_cadence_s, 6),
            "fms_interval_s": round(self.fms_interval_s, 6),
            "fms_abort_threshold": self.fms_abort_threshold,
            "fms_probe_schedule_s": list(self._probe_schedule),
            "protocol_digest_sha256": self.protocol_digest_sha256(),
            "stimuli": [s.to_wire_dict() for s in self._stimuli],
        }

    @classmethod
    def from_protocol_manifest(
        cls,
        manifest: Mapping[str, Any],
        *,
        enforce_fms_gate: bool = True,
    ) -> ContinuousWorkBattery:
        """Reconstruct a synchronized battery from an exported JSON manifest."""
        if manifest.get("schema") != WIRE_SCHEMA_VERSION:
            raise ValueError(f"Unsupported manifest schema {manifest.get('schema')!r}")
        stimuli = [
            WorkTrialStimulus.from_wire_dict(item) for item in manifest["stimuli"]
        ]
        probes = [float(t) for t in manifest["fms_probe_schedule_s"]]
        battery = cls(
            duration_s=float(manifest["duration_s"]),
            block_duration_s=float(manifest["block_duration_s"]),
            trial_cadence_s=float(manifest["trial_cadence_s"]),
            fms_interval_s=float(manifest["fms_interval_s"]),
            fms_abort_threshold=int(manifest["fms_abort_threshold"]),
            seed=int(manifest.get("seed", 0)),
            enforce_fms_gate=enforce_fms_gate,
            _precomputed_stimuli=stimuli,
            _precomputed_probe_times=probes,
        )
        expected = manifest.get("protocol_digest_sha256")
        if expected is not None and battery.protocol_digest_sha256() != str(expected):
            raise ValueError("Protocol SHA-256 digest mismatch against manifest")
        return battery

    def pending_fms_probe_time(self, elapsed_s: float) -> float | None:
        """Return the due FMS probe timestamp if due at ``elapsed_s``."""
        t = _finite_nonneg(elapsed_s, "elapsed_s")
        if self._probe_cursor < len(self._probe_schedule):
            due_t = self._probe_schedule[self._probe_cursor]
            if t + 1e-9 >= due_t:
                return due_t
        return None

    def record_fms_probe(
        self,
        fms_rating: int,
        *,
        recorded_time_s: float | None = None,
        msi_percent: float | None = None,
    ) -> FmsProbeRecord:
        """Record an FMS probe rating and trigger immediate abort if >= threshold."""
        if self._probe_cursor < len(self._probe_schedule):
            sched_t = self._probe_schedule[self._probe_cursor]
            p_idx = self._probe_cursor
            self._probe_cursor += 1
        else:
            sched_t = (
                self.duration_s if recorded_time_s is None else float(recorded_time_s)
            )
            p_idx = len(self._probes)

        rec_t = sched_t if recorded_time_s is None else float(recorded_time_s)
        abort_now = int(fms_rating) >= self.fms_abort_threshold
        rec = FmsProbeRecord(
            probe_index=p_idx,
            scheduled_time_s=sched_t,
            recorded_time_s=rec_t,
            fms_rating=int(fms_rating),
            msi_percent=msi_percent,
            triggered_abort=abort_now,
        )
        self._probes.append(rec)
        if abort_now and not self.aborted:
            self.aborted = True
            self.abort_reason = "fms_threshold_exceeded"
            self.abort_time_s = rec_t
        return rec

    def next_trial(self, *, elapsed_s: float | None = None) -> WorkTrialStimulus | None:
        """Fetch the next trial stimulus, enforcing FMS probe safety gating."""
        if self.aborted or self._cursor >= len(self._stimuli):
            return None
        stim = self._stimuli[self._cursor]
        check_t = stim.scheduled_onset_s if elapsed_s is None else float(elapsed_s)
        due = self.pending_fms_probe_time(check_t)
        if self.enforce_fms_gate and due is not None:
            raise RuntimeError(
                f"Mandatory FMS probe at {due:.1f}s must be recorded before advancing"
            )
        self._cursor += 1
        return stim

    def record_outcome(self, outcome: WorkTrialOutcome) -> None:
        """Record a completed trial outcome."""
        if self.aborted:
            msg = "Cannot record trial outcomes after ethical session abort"
            raise RuntimeError(msg)
        self._outcomes.append(outcome)

    def summarize(self) -> WorkBatteryReport:
        """Aggregate per-block accuracy, throughput, and temporal degradation slopes."""
        n_blocks = max(
            1, int(math.ceil(self.duration_s / self.block_duration_s - 1e-9))
        )
        stim_by_id = {s.trial_id: s for s in self._stimuli}
        grouped: dict[int, list[WorkTrialOutcome]] = {b: [] for b in range(n_blocks)}
        for out in self._outcomes:
            if 0 <= out.block_index < n_blocks:
                grouped[out.block_index].append(out)

        block_summaries: list[BlockDegradationSummary] = []
        midpoints_min: list[float] = []
        mt_series: list[float] = []
        err_series: list[float] = []
        tp_series: list[float] = []
        tp_midpoints_min: list[float] = []

        for b_idx in range(n_blocks):
            items = grouped[b_idx]
            if not items:
                continue
            t_start = b_idx * self.block_duration_s
            t_end = min(self.duration_s, (b_idx + 1) * self.block_duration_s)
            mts = [o.completion_time_s for o in items]
            errs = [0.0 if o.correct else 1.0 for o in items]

            text_items = [o for o in items if o.kind == "text_comprehension"]
            text_acc = (
                float(np.mean([1.0 if o.correct else 0.0 for o in text_items]))
                if text_items
                else 1.0
            )

            entry_items = [o for o in items if o.kind == "data_entry"]
            total_chars = sum(max(1, o.target_length) for o in entry_items)
            cer = (
                sum(o.edit_distance for o in entry_items) / total_chars
                if entry_items
                else 0.0
            )

            pt_items = [o for o in items if o.kind == "spatial_pointing"]
            if pt_items:
                nom_tp = float(
                    np.mean(
                        [
                            o.index_of_difficulty_bits / o.completion_time_s
                            for o in pt_items
                        ]
                    )
                )
                ep_errs = np.array(
                    [o.endpoint_error_m for o in pt_items], dtype=np.float64
                )
                sd_err = (
                    float(np.std(ep_errs, ddof=1))
                    if len(ep_errs) > 1
                    else float(max(ep_errs[0], 1e-3))
                )
                we = max(1e-3, 4.133 * max(sd_err, 1e-3))
                amps = [
                    stim_by_id[o.trial_id].amplitude_m
                    for o in pt_items
                    if o.trial_id in stim_by_id
                ]
                mean_amp = float(np.mean(amps)) if amps else 0.25
                id_eff = math.log2(mean_amp / we + 1.0)
                eff_tp = id_eff / float(
                    np.mean([o.completion_time_s for o in pt_items])
                )
                tp_midpoints_min.append(0.5 * (t_start + t_end) / 60.0)
                tp_series.append(nom_tp)
            else:
                nom_tp = 0.0
                eff_tp = 0.0

            mean_mt = float(np.mean(mts))
            mean_err = float(np.mean(errs))
            mid_min = 0.5 * (t_start + t_end) / 60.0
            midpoints_min.append(mid_min)
            mt_series.append(mean_mt)
            err_series.append(mean_err)

            block_summaries.append(
                BlockDegradationSummary(
                    block_index=b_idx,
                    start_time_s=t_start,
                    end_time_s=t_end,
                    n_trials=len(items),
                    mean_completion_time_s=mean_mt,
                    error_rate=mean_err,
                    text_accuracy=text_acc,
                    data_entry_cer=float(cer),
                    pointing_throughput_bps=nom_tp,
                    effective_pointing_throughput_bps=eff_tp,
                )
            )

        return WorkBatteryReport(
            blocks=tuple(block_summaries),
            fms_probes=tuple(self._probes),
            aborted=self.aborted,
            abort_reason=self.abort_reason,
            abort_time_s=self.abort_time_s,
            completion_time_slope_s_per_min=_linear_slope(midpoints_min, mt_series),
            error_rate_slope_per_min=_linear_slope(midpoints_min, err_series),
            pointing_throughput_slope_bps_per_min=_linear_slope(
                tp_midpoints_min, tp_series
            ),
            protocol_digest_sha256=self.protocol_digest_sha256(),
        )
