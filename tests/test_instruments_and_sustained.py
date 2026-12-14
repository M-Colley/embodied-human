"""Tests for psychometric scales, Williams counterbalancing, and sustained sessions."""

from __future__ import annotations

import numpy as np
import pytest

from embodied_human.instruments import (
    FMSParameters,
    msi_to_fms,
    probe_fms,
    score_ssq,
    score_sus,
    score_ueq_s,
    screen_vimssq,
    williams_latin_square,
)
from embodied_human.sustained import (
    PostureSample,
    SustainedSessionConfig,
    default_work_battery,
    evaluate_postural_strain,
    run_sustained_session,
)


def test_ssq_sus_ueq_s_and_vimssq_scoring() -> None:
    # Zero ratings -> all zero SSQ subscales
    zero = score_ssq([0] * 16)
    assert zero.total == pytest.approx(0.0)

    # Known single-symptom weights (nausea appears in Nausea and Disorientation)
    nausea_only = score_ssq({"nausea": 2})
    assert nausea_only.nausea == pytest.approx(2 * 9.54)
    assert nausea_only.oculomotor == pytest.approx(0.0)
    assert nausea_only.disorientation == pytest.approx(2 * 13.92)
    assert nausea_only.total == pytest.approx(3.74 * (2 + 0 + 2))
    assert nausea_only.delta_from(zero).total == pytest.approx(nausea_only.total)

    # SUS extremes and midpoint
    assert score_sus([5, 1, 5, 1, 5, 1, 5, 1, 5, 1]) == pytest.approx(100.0)
    assert score_sus([1, 5, 1, 5, 1, 5, 1, 5, 1, 5]) == pytest.approx(0.0)
    assert score_sus([3] * 10) == pytest.approx(50.0)

    # UEQ-S pragmatic vs hedonic
    ueq = score_ueq_s([2, 2, 2, 2, -1, -1, -1, -1])
    assert ueq.pragmatic == pytest.approx(2.0)
    assert ueq.hedonic == pytest.approx(-1.0)
    assert ueq.overall == pytest.approx(0.5)

    # VIMSSQ screening cutoff
    ok, mult_low = screen_vimssq(25.0, cutoff=50.0)
    excl, mult_high = screen_vimssq(65.0, cutoff=50.0)
    assert ok and not excl
    assert mult_high > mult_low


@pytest.mark.parametrize("n_cond", [2, 3, 4, 5, 6])
def test_williams_latin_square_position_and_carryover_balance(n_cond: int) -> None:
    sq = williams_latin_square(n_cond)
    expected_rows = n_cond if (n_cond % 2 == 0) else 2 * n_cond
    assert sq.shape == (expected_rows, n_cond)

    # Every row is a permutation of 0..n-1
    for row in sq:
        assert sorted(row.tolist()) == list(range(n_cond))

    # Every condition appears equally often in every column position
    expected_col_count = expected_rows // n_cond
    for col in range(n_cond):
        counts = np.bincount(sq[:, col], minlength=n_cond)
        assert np.all(counts == expected_col_count)

    # First-order carryover balance: every ordered pair (a -> b) occurs equally often
    transitions = np.zeros((n_cond, n_cond), dtype=int)
    for row in sq:
        for k in range(n_cond - 1):
            transitions[row[k], row[k + 1]] += 1
    off_diag = [
        transitions[i, j] for i in range(n_cond) for j in range(n_cond) if i != j
    ]
    assert len(set(off_diag)) == 1
    assert off_diag[0] == expected_rows // n_cond


def test_fms_monotonicity_postural_strain_and_sustained_session_abort() -> None:
    fms_vals = msi_to_fms(np.array([0.0, 5.0, 15.0, 45.0]))
    assert fms_vals[0] == pytest.approx(0.0)
    assert np.all(np.diff(fms_vals) > 0.0)
    assert fms_vals[2] == pytest.approx(10.0)

    strain = evaluate_postural_strain(
        [
            PostureSample(
                time_s=1.0,
                neck_flexion_deg=28.0,
                shoulder_elevation_deg=55.0,
                reach_distance_m=0.65,
            ),
            PostureSample(
                time_s=2.0,
                neck_flexion_deg=10.0,
                shoulder_elevation_deg=20.0,
                reach_distance_m=0.35,
            ),
        ],
        neck_flexion_limit_deg=20.0,
        shoulder_elevation_limit_deg=45.0,
        max_reach_m=0.60,
    )
    assert strain.sustained_neck_flexion_fraction == pytest.approx(0.5)
    assert strain.elevated_shoulder_fraction == pytest.approx(0.5)
    assert strain.reach_violation_fraction == pytest.approx(0.5)
    assert 0.0 < strain.strain_index <= 1.0

    battery = default_work_battery(total_minutes=15.0)
    assert len(battery) == 6

    # Static session completes all blocks with mild fatigue-driven throughput decrease
    static_res = run_sustained_session(
        battery,
        config=SustainedSessionConfig(dt_s=1.0, probe_interval_s=300.0),
        seed=0,
    )
    assert not static_res.aborted_early
    assert len(static_res.blocks) == 6
    assert static_res.throughput_degradation_ratio < 1.0

    # Strong ~0.2 Hz vertical heave triggers vestibular MSI -> FMS abort criterion
    t = np.arange(0.0, 900.0, 0.5)
    heave_acc = np.column_stack(
        (np.zeros_like(t), np.zeros_like(t), 3.2 * np.sin(2.0 * np.pi * 0.2 * t))
    )
    motion_res = run_sustained_session(
        battery,
        config=SustainedSessionConfig(
            dt_s=0.5,
            probe_interval_s=120.0,
            susceptibility=2.5,
            fms_params=FMSParameters(half_msi=4.0, abort_threshold=8.0),
        ),
        head_acceleration=heave_acc,
        seed=0,
    )
    assert motion_res.aborted_early
    assert motion_res.abort_time_s is not None
    assert motion_res.post_ssq_delta.total > static_res.post_ssq_delta.total
    assert probe_fms(
        120.0, 20.0, params=FMSParameters(half_msi=4.0, abort_threshold=8.0)
    ).should_abort
