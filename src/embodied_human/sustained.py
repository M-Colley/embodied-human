"""Extended-duration multi-block work session battery and postural strain metrics."""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Literal

import numpy as np
from numpy.typing import NDArray

from .fatigue import ThreeCompartment
from .instruments import (
    FMSParameters,
    FMSProbe,
    SSQScore,
    probe_fms,
    score_ssq,
)
from .vestibular import GRAVITY, VestibularTracker

TaskKind = Literal["reading", "data_entry", "pointing"]


def _finite_pos(value: float, name: str) -> float:
    if (
        isinstance(value, bool)
        or not math.isfinite(float(value))
        or float(value) <= 0.0
    ):
        raise ValueError(f"{name} must be finite and positive")
    return float(value)


@dataclass(frozen=True)
class PostureSample:
    """Instantaneous upper-body ergonomic angles and reach distance."""

    time_s: float
    neck_flexion_deg: float
    neck_twist_deg: float = 0.0
    shoulder_elevation_deg: float = 15.0
    reach_distance_m: float = 0.35


@dataclass(frozen=True)
class PosturalStrainSummary:
    """Aggregated cervical and upper-limb ergonomic strain indicators."""

    mean_neck_flexion_deg: float
    sustained_neck_flexion_fraction: float
    elevated_shoulder_fraction: float
    reach_violation_fraction: float
    strain_index: float


def evaluate_postural_strain(
    samples: Sequence[PostureSample],
    *,
    neck_flexion_limit_deg: float = 20.0,
    shoulder_elevation_limit_deg: float = 45.0,
    max_reach_m: float = 0.60,
) -> PosturalStrainSummary:
    """Quantify cervical flexion, shoulder elevation, and reach-envelope strain."""
    if not samples:
        raise ValueError("samples must contain at least one PostureSample")
    neck_lim = _finite_pos(neck_flexion_limit_deg, "neck_flexion_limit_deg")
    sh_lim = _finite_pos(shoulder_elevation_limit_deg, "shoulder_elevation_limit_deg")
    reach_lim = _finite_pos(max_reach_m, "max_reach_m")

    flex = np.array([float(s.neck_flexion_deg) for s in samples], dtype=np.float64)
    twist = np.array([abs(float(s.neck_twist_deg)) for s in samples], dtype=np.float64)
    shoulder = np.array(
        [float(s.shoulder_elevation_deg) for s in samples], dtype=np.float64
    )
    reach = np.array([float(s.reach_distance_m) for s in samples], dtype=np.float64)
    if not (
        np.isfinite(flex).all()
        and np.isfinite(twist).all()
        and np.isfinite(shoulder).all()
        and np.isfinite(reach).all()
    ):
        raise ValueError("PostureSample fields must be finite")

    neck_exceed = float(np.mean(np.abs(flex) > neck_lim))
    sh_exceed = float(np.mean(shoulder > sh_lim))
    reach_exceed = float(np.mean(reach > reach_lim))

    # Normalized RULA-inspired cervical + upper-limb composite strain in [0, 1]
    neck_load = np.clip(np.abs(flex) / (2.0 * neck_lim) + 0.3 * twist / 45.0, 0.0, 1.0)
    arm_load = np.clip(
        0.6 * np.maximum(0.0, shoulder) / (2.0 * sh_lim)
        + 0.4 * np.maximum(0.0, reach - 0.7 * reach_lim) / (0.5 * reach_lim),
        0.0,
        1.0,
    )
    composite = float(np.mean(0.55 * neck_load + 0.45 * arm_load))
    return PosturalStrainSummary(
        mean_neck_flexion_deg=float(np.mean(np.abs(flex))),
        sustained_neck_flexion_fraction=neck_exceed,
        elevated_shoulder_fraction=sh_exceed,
        reach_violation_fraction=reach_exceed,
        strain_index=composite,
    )


@dataclass(frozen=True)
class TaskBlockSpec:
    """One block in an alternating sustained cognitive-motor work battery."""

    kind: TaskKind
    duration_s: float = 150.0
    index_of_difficulty_bits: float = 3.5
    neck_flexion_deg: float = 18.0
    shoulder_load_mvc: float = 0.14
    hand_load_mvc: float = 0.10
    trunk_load_mvc: float = 0.08
    reach_distance_m: float = 0.42

    def __post_init__(self) -> None:
        if self.kind not in {"reading", "data_entry", "pointing"}:
            raise ValueError(f"Unknown task block kind {self.kind!r}")
        _finite_pos(self.duration_s, "duration_s")
        _finite_pos(self.index_of_difficulty_bits, "index_of_difficulty_bits")
        for label in ("shoulder_load_mvc", "hand_load_mvc", "trunk_load_mvc"):
            val = float(getattr(self, label))
            if not math.isfinite(val) or not 0.0 <= val <= 1.0:
                raise ValueError(f"{label} must lie in [0, 1]")


@dataclass(frozen=True)
class SustainedSessionConfig:
    """Configuration for a multi-block extended session (e.g. 25-30 minutes)."""

    dt_s: float = 0.2
    probe_interval_s: float = 600.0
    susceptibility: float = 1.0
    fms_params: FMSParameters = field(default_factory=FMSParameters)
    max_reach_m: float = 0.60


@dataclass(frozen=True)
class BlockOutcome:
    """Performance, physiological fatigue, and sickness metrics for one block."""

    block_index: int
    kind: TaskKind
    start_time_s: float
    end_time_s: float
    mean_completion_time_s: float
    error_rate: float
    throughput_bps: float
    min_muscle_capacity: float
    end_msi_percent: float
    end_fms_continuous: float


@dataclass(frozen=True)
class SustainedSessionResult:
    """Complete multi-block session trajectory, sickness probes, and strain summary."""

    blocks: tuple[BlockOutcome, ...]
    fms_probes: tuple[FMSProbe, ...]
    aborted_early: bool
    abort_time_s: float | None
    throughput_degradation_ratio: float
    postural_strain: PosturalStrainSummary
    post_ssq_delta: SSQScore


def default_work_battery(total_minutes: float = 30.0) -> tuple[TaskBlockSpec, ...]:
    """Build an alternating reading, data-entry, and pointing battery."""
    mins = _finite_pos(total_minutes, "total_minutes")
    block_dur = 150.0  # 2.5-minute blocks -> 12 blocks in 30 minutes
    n_blocks = max(3, int(round((mins * 60.0) / block_dur)))
    templates = (
        TaskBlockSpec(
            kind="reading",
            duration_s=block_dur,
            index_of_difficulty_bits=2.5,
            neck_flexion_deg=22.0,
            shoulder_load_mvc=0.05,
            hand_load_mvc=0.03,
            trunk_load_mvc=0.08,
            reach_distance_m=0.32,
        ),
        TaskBlockSpec(
            kind="data_entry",
            duration_s=block_dur,
            index_of_difficulty_bits=3.8,
            neck_flexion_deg=24.0,
            shoulder_load_mvc=0.14,
            hand_load_mvc=0.18,
            trunk_load_mvc=0.10,
            reach_distance_m=0.44,
        ),
        TaskBlockSpec(
            kind="pointing",
            duration_s=block_dur,
            index_of_difficulty_bits=4.4,
            neck_flexion_deg=15.0,
            shoulder_load_mvc=0.24,
            hand_load_mvc=0.12,
            trunk_load_mvc=0.11,
            reach_distance_m=0.52,
        ),
    )
    return tuple(templates[i % 3] for i in range(n_blocks))


def run_sustained_session(
    blocks: Sequence[TaskBlockSpec],
    *,
    config: SustainedSessionConfig = SustainedSessionConfig(),
    head_acceleration: NDArray[np.float64] | None = None,
    head_angular_velocity: NDArray[np.float64] | None = None,
    seed: int = 0,
) -> SustainedSessionResult:
    """Simulate an extended multi-block session with fatigue, MSI, and FMS probes.

    Args:
        blocks: Ordered sequence of task blocks comprising the session.
        config: Integration timestep, FMS probe cadence, and susceptibility settings.
        head_acceleration: Optional ``(T, 3)`` head acceleration in FLU [m/s^2].
        head_angular_velocity: Optional ``(T, 3)`` head angular rate in FLU [rad/s].
        seed: Deterministic RNG seed for trial-level motor variability.

    Returns:
        :class:`SustainedSessionResult` with per-block throughput, FMS probes,
        early-abort status, postural strain summary, and post-session SSQ delta.
    """
    if not blocks:
        raise ValueError("blocks must contain at least one TaskBlockSpec")
    dt = _finite_pos(config.dt_s, "config.dt_s")
    probe_dt = _finite_pos(config.probe_interval_s, "config.probe_interval_s")

    rng = np.random.default_rng(seed)
    fatigue = ThreeCompartment()
    vestibular = VestibularTracker()

    total_steps = sum(max(1, int(round(b.duration_s / dt))) for b in blocks)
    if head_acceleration is None:
        acc_stream = np.zeros((total_steps, 3), dtype=np.float64)
    else:
        acc_raw = np.asarray(head_acceleration, dtype=np.float64)
        if acc_raw.ndim != 2 or acc_raw.shape[1] != 3 or len(acc_raw) == 0:
            raise ValueError("head_acceleration must have shape (T, 3)")
        idx = np.arange(total_steps) % len(acc_raw)
        acc_stream = acc_raw[idx]

    if head_angular_velocity is None:
        omega_stream = np.zeros((total_steps, 3), dtype=np.float64)
    else:
        w_raw = np.asarray(head_angular_velocity, dtype=np.float64)
        if w_raw.ndim != 2 or w_raw.shape[1] != 3 or len(w_raw) == 0:
            raise ValueError("head_angular_velocity must have shape (T, 3)")
        idx = np.arange(total_steps) % len(w_raw)
        omega_stream = w_raw[idx]

    outcomes: list[BlockOutcome] = []
    probes: list[FMSProbe] = []
    postures: list[PostureSample] = []

    t_now = 0.0
    next_probe_t = probe_dt
    step_cursor = 0
    aborted = False
    abort_time: float | None = None

    for b_idx, block in enumerate(blocks):
        n_steps = max(1, int(round(block.duration_s / dt)))
        t_start = t_now
        cap_min = 1.0
        acc_rms_accum = 0.0

        for _ in range(n_steps):
            a_t = acc_stream[step_cursor]
            w_t = omega_stream[step_cursor]
            step_cursor += 1
            t_now += dt

            # Tilt gravity vector slightly by neck flexion in head FLU frame
            flex_rad = math.radians(block.neck_flexion_deg)
            g_head = np.array(
                [GRAVITY * math.sin(flex_rad), 0.0, GRAVITY * math.cos(flex_rad)],
                dtype=np.float64,
            )
            _, msi_arr = vestibular.step(dt, a_t, w_t, g_head)
            msi_val = float(msi_arr)

            caps = fatigue.step(
                dt,
                {
                    "shoulder": block.shoulder_load_mvc,
                    "hand": block.hand_load_mvc,
                    "trunk": block.trunk_load_mvc,
                },
            )
            cap_min = min(cap_min, min(caps.values()))
            acc_rms_accum += float(np.dot(a_t, a_t))

            sh_elev = 20.0 + 55.0 * block.shoulder_load_mvc
            postures.append(
                PostureSample(
                    time_s=t_now,
                    neck_flexion_deg=block.neck_flexion_deg,
                    neck_twist_deg=0.0,
                    shoulder_elevation_deg=sh_elev,
                    reach_distance_m=block.reach_distance_m,
                )
            )

            if t_now + 1e-9 >= next_probe_t:
                p = probe_fms(
                    t_now,
                    msi_val,
                    susceptibility=config.susceptibility,
                    params=config.fms_params,
                )
                probes.append(p)
                next_probe_t += probe_dt
                if p.should_abort:
                    aborted = True
                    abort_time = t_now
                    break

        msi_end = float(vestibular.msi)
        final_probe = probe_fms(
            t_now,
            msi_end,
            susceptibility=config.susceptibility,
            params=config.fms_params,
        )
        acc_rms = math.sqrt(acc_rms_accum / max(1, int(round((t_now - t_start) / dt))))

        # Couple fatigue deficit, motion disturbance, and sickness to speed and accuracy
        fatigue_deficit = max(0.0, 1.0 - cap_min)
        sickness_norm = final_probe.fms_continuous / 20.0
        motion_penalty = 0.09 * acc_rms if block.kind != "reading" else 0.03 * acc_rms
        base_mt = 0.18 + 0.14 * block.index_of_difficulty_bits
        noise_scale = 1.0 + 0.03 * float(rng.standard_normal())
        mean_mt = max(
            0.15,
            base_mt
            * (1.0 + 0.55 * fatigue_deficit + 0.40 * sickness_norm + motion_penalty)
            * noise_scale,
        )
        err_rate = float(
            np.clip(
                0.025 + 0.18 * fatigue_deficit + 0.14 * sickness_norm + 0.05 * acc_rms,
                0.0,
                0.95,
            )
        )
        # Effective throughput (bits/s) penalized by error rate
        eff_bits = block.index_of_difficulty_bits * max(0.1, 1.0 - err_rate)
        throughput = eff_bits / mean_mt

        outcomes.append(
            BlockOutcome(
                block_index=b_idx,
                kind=block.kind,
                start_time_s=t_start,
                end_time_s=t_now,
                mean_completion_time_s=mean_mt,
                error_rate=err_rate,
                throughput_bps=throughput,
                min_muscle_capacity=cap_min,
                end_msi_percent=msi_end,
                end_fms_continuous=final_probe.fms_continuous,
            )
        )
        if aborted:
            break

    if not probes:
        probes.append(
            probe_fms(
                t_now,
                float(vestibular.msi),
                susceptibility=config.susceptibility,
                params=config.fms_params,
            )
        )

    strain = evaluate_postural_strain(postures, max_reach_m=config.max_reach_m)
    # Compare final completed block of matching kind against initial throughput
    first_kind = outcomes[0].kind
    same_kind = [o for o in outcomes if o.kind == first_kind]
    ref_tp = same_kind[0].throughput_bps
    end_tp = (
        same_kind[-1].throughput_bps
        if len(same_kind) > 1
        else outcomes[-1].throughput_bps
    )
    tp_ratio = end_tp / max(ref_tp, 1e-9)

    fms_end_norm = min(1.0, probes[-1].fms_continuous / 20.0)
    fat_end_norm = min(1.0, max(0.0, 1.0 - outcomes[-1].min_muscle_capacity))
    pre_ssq = score_ssq([0.0] * 16)
    post_ssq = score_ssq(
        {
            "general_discomfort": min(
                3.0, 1.8 * fms_end_norm + 1.2 * strain.strain_index
            ),
            "fatigue": min(3.0, 2.4 * fat_end_norm + 0.6 * strain.strain_index),
            "eyestrain": min(3.0, 1.5 * fms_end_norm + 0.8 * fat_end_norm),
            "difficulty_focusing": min(3.0, 1.6 * fms_end_norm),
            "nausea": min(3.0, 2.6 * fms_end_norm),
            "difficulty_concentrating": min(
                3.0, 1.4 * fms_end_norm + 1.0 * fat_end_norm
            ),
            "fullness_of_head": min(3.0, 1.8 * fms_end_norm),
            "dizziness_eyes_open": min(3.0, 2.0 * fms_end_norm),
            "vertigo": min(3.0, 1.7 * fms_end_norm),
            "stomach_awareness": min(3.0, 2.2 * fms_end_norm),
        }
    )

    return SustainedSessionResult(
        blocks=tuple(outcomes),
        fms_probes=tuple(probes),
        aborted_early=aborted,
        abort_time_s=abort_time,
        throughput_degradation_ratio=float(tp_ratio),
        postural_strain=strain,
        post_ssq_delta=post_ssq.delta_from(pre_ssq),
    )
