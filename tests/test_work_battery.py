"""Tests for the seed-synchronized dual-runtime ContinuousWorkBattery."""

from __future__ import annotations

import pytest

from embodied_human.work_battery import (
    ContinuousWorkBattery,
    FmsProbeRecord,
    WorkTrialOutcome,
    WorkTrialStimulus,
    grade_trial_response,
    levenshtein_distance,
)


def test_seed_synchronization_manifest_roundtrip_and_wire_schema() -> None:
    bat_python = ContinuousWorkBattery(
        duration_s=1800.0,
        block_duration_s=300.0,
        trial_cadence_s=15.0,
        fms_interval_s=600.0,
        fms_abort_threshold=14,
        seed=42,
    )
    bat_same_seed = ContinuousWorkBattery(seed=42)
    bat_other_seed = ContinuousWorkBattery(seed=99)

    assert len(bat_python.stimuli) == 120
    assert bat_python.fms_probe_schedule_s == (600.0, 1200.0, 1800.0)
    assert bat_python.protocol_digest_sha256() == bat_same_seed.protocol_digest_sha256()
    assert (
        bat_python.protocol_digest_sha256() != bat_other_seed.protocol_digest_sha256()
    )

    manifest = bat_python.export_protocol_manifest()
    bat_unity = ContinuousWorkBattery.from_protocol_manifest(manifest)
    assert bat_unity.protocol_digest_sha256() == bat_python.protocol_digest_sha256()
    assert bat_unity.stimuli == bat_python.stimuli

    for sample in bat_python.stimuli[:6]:
        reconstructed = WorkTrialStimulus.from_wire_json(sample.to_wire_json())
        assert reconstructed == sample


def test_mandatory_fms_probe_gating_and_ethical_abort_threshold() -> None:
    battery = ContinuousWorkBattery(
        duration_s=1800.0,
        block_duration_s=300.0,
        trial_cadence_s=30.0,
        fms_interval_s=600.0,
        fms_abort_threshold=14,
        seed=7,
    )

    # Advance through first 10 minutes (trials 0..19 covering 0s..570s)
    for _ in range(20):
        stim = battery.next_trial()
        assert stim is not None
        assert stim.scheduled_onset_s < 600.0

    # At 600s, advancing without recording the mandatory FMS probe must raise
    assert battery.pending_fms_probe_time(600.0) == pytest.approx(600.0)
    with pytest.raises(RuntimeError, match="Mandatory FMS probe"):
        battery.next_trial()

    # Record safe FMS rating at 600s (rating = 5 < 14) -> session continues
    probe1 = battery.record_fms_probe(5, recorded_time_s=600.0, msi_percent=4.2)
    assert not probe1.triggered_abort
    assert FmsProbeRecord.from_wire_dict(probe1.to_wire_dict()) == probe1
    assert not battery.aborted

    for _ in range(20):
        stim = battery.next_trial()
        assert stim is not None
        assert 600.0 <= stim.scheduled_onset_s < 1200.0

    # At 1200s, record FMS = 14 (>= threshold 14) -> immediate ethical abort
    probe2 = battery.record_fms_probe(14, recorded_time_s=1200.0, msi_percent=22.5)
    assert probe2.triggered_abort
    assert battery.aborted
    assert battery.abort_reason == "fms_threshold_exceeded"
    assert battery.abort_time_s == pytest.approx(1200.0)
    assert battery.next_trial() is None


def test_trial_grading_iso_throughput_and_degradation_slopes() -> None:
    assert levenshtein_distance("ABC-123", "ABC-123") == 0
    assert levenshtein_distance("ABC-123", "ABX-12") == 2

    battery = ContinuousWorkBattery(
        duration_s=1800.0,
        block_duration_s=300.0,
        trial_cadence_s=30.0,
        fms_interval_s=600.0,
        fms_abort_threshold=15,
        seed=11,
    )

    while True:
        # Clear any due FMS probe with sub-threshold rating
        peek_idx = len(battery.outcomes)
        if peek_idx < len(battery.stimuli):
            due = battery.pending_fms_probe_time(
                battery.stimuli[peek_idx].scheduled_onset_s
            )
            if due is not None:
                battery.record_fms_probe(4, recorded_time_s=due)

        stim = battery.next_trial()
        if stim is None:
            break

        # Progressive fatigue/motion degradation across blocks 0..5
        b = stim.block_index
        mt = 0.85 + 0.18 * b
        if stim.kind == "text_comprehension":
            wrong = (b >= 3) and (stim.trial_id % 2 == 0)
            choice = (
                (stim.correct_choice_index + 1) % len(stim.choices)
                if wrong
                else stim.correct_choice_index
            )
            out = grade_trial_response(
                stim,
                onset_s=stim.scheduled_onset_s,
                completion_time_s=mt,
                choice_index=choice,
            )
        elif stim.kind == "data_entry":
            entered = (
                stim.target_string[:-1] + "Z"
                if (b >= 2 and stim.trial_id % 2 == 1)
                else stim.target_string
            )
            out = grade_trial_response(
                stim,
                onset_s=stim.scheduled_onset_s,
                completion_time_s=mt,
                entered_text=entered,
            )
        else:
            offset = 0.002 + 0.006 * b
            ep = (
                stim.target_flu_m[0] + offset,
                stim.target_flu_m[1],
                stim.target_flu_m[2],
            )
            out = grade_trial_response(
                stim,
                onset_s=stim.scheduled_onset_s,
                completion_time_s=mt,
                endpoint_flu_m=ep,
            )
        assert WorkTrialOutcome.from_wire_dict(out.to_wire_dict()) == out
        battery.record_outcome(out)

    # Final 1800s probe
    if battery.pending_fms_probe_time(1800.0) is not None:
        battery.record_fms_probe(6, recorded_time_s=1800.0)

    report = battery.summarize()
    assert not report.aborted
    assert len(report.blocks) == 6
    assert len(report.fms_probes) == 3
    assert report.completion_time_slope_s_per_min > 0.02
    assert report.error_rate_slope_per_min > 0.0
    assert report.pointing_throughput_slope_bps_per_min < -0.02
    assert report.blocks[0].effective_pointing_throughput_bps > 0.0
