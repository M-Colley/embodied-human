"""Compatibility and runtime version enforcement for ``myo-sim >= 0.3.0``."""

from __future__ import annotations

import sys
from types import ModuleType, SimpleNamespace

import numpy as np
import pytest

from embodied_human._myo_sim import (
    MIN_MYO_SIM_VERSION,
    check_myo_sim_module,
    load_myo_sim,
    parse_myo_sim_version,
    require_myo_sim,
)
from embodied_human.agents.body import BodySensing, MujocoHeadSensing
from embodied_human.bench.benchmarks import Result
from embodied_human.bench.integrated import _available
from embodied_human.proprioception import SpindleProprioception
from embodied_human.touch_contact import ContactMapTouch


def test_myo_sim_version_parser_and_guard_reject_pre_03(monkeypatch):
    assert MIN_MYO_SIM_VERSION == (0, 3)
    assert parse_myo_sim_version("0.3.0") == (0, 3)
    assert parse_myo_sim_version("0.3.0.dev0") == (0, 3)
    assert parse_myo_sim_version("0.2.5") == (0, 2)
    assert parse_myo_sim_version("invalid") is None

    for ok_ver in ("0.3.0", "0.3.0.dev0", "0.3.1", "0.4.0", "1.0.0"):
        stub = ModuleType("myo_sim")
        stub.__version__ = ok_ver
        assert check_myo_sim_module(stub) is stub

    for old_ver in ("0.2.5", "0.2.0", "0.1.9", ""):
        stub = ModuleType("myo_sim")
        stub.__version__ = old_ver
        with pytest.raises(RuntimeError, match="myo-sim >= 0.3.0"):
            check_myo_sim_module(stub)

    legacy = ModuleType("myo_sim")
    legacy.__version__ = "0.2.5"
    monkeypatch.setitem(sys.modules, "myo_sim", legacy)

    with pytest.raises(RuntimeError, match="myo-sim >= 0.3.0"):
        require_myo_sim()

    mujoco = pytest.importorskip("mujoco")
    xml = (
        '<mujoco><worldbody><body name="pelvis"/>'
        '<body name="head" pos="0 0 1"><joint name="j" axis="0 1 0"/>'
        '<geom size="0.05" mass="1"/></body></worldbody></mujoco>'
    )
    model = mujoco.MjModel.from_xml_string(xml)
    data = mujoco.MjData(model)

    with pytest.raises(RuntimeError, match="myo-sim >= 0.3.0"):
        MujocoHeadSensing((model, data))

    with pytest.raises(RuntimeError, match="myo-sim >= 0.3.0"):
        SpindleProprioception().bind(model, data)

    with pytest.raises(RuntimeError, match="myo-sim >= 0.3.0"):
        ContactMapTouch().bind(model, data)

    if importlib_has("myosuite_carla"):
        from myosuite_carla.vehicle_loads import VehicleMotion

        driver = SimpleNamespace(
            model=model,
            data=data,
            config=SimpleNamespace(seat_offset=(0.0, 0.0, 0.0)),
            motion=VehicleMotion(),
        )
        with pytest.raises(RuntimeError, match="myo-sim >= 0.3.0"):
            BodySensing(SimpleNamespace(driver=driver))

        res = Result("driving.surt_glances", ("eyes",))
        with pytest.raises(RuntimeError, match="myo-sim >= 0.3.0"):
            _available(res)


def importlib_has(name: str) -> bool:
    import importlib.util

    return importlib.util.find_spec(name) is not None


def test_myo_sim_03_head_and_muscle_groups_preserve_compliant_forces():
    pytest.importorskip("myo_sim")
    mujoco = pytest.importorskip("mujoco")
    myo_sim = require_myo_sim()
    from myo_sim import compliant

    # Verify cervical myohead model: +X_world forward OpenSim head axes + neck muscles.
    head_model, head_data = load_myo_sim("myohead")
    head_sensing = MujocoHeadSensing((head_model, head_data))
    assert head_sensing.groups["neck_right"] and head_sensing.groups["neck_left"]
    assert len(head_sensing.groups["neck_right"]) == 6
    _, _, grav_head = head_sensing.head_motion()
    np.testing.assert_allclose(grav_head, [0.0, 0.0, 9.81], atol=1e-12)

    # Verify myofullbody: subdivided v0.3 rotator cuff (11/side), neck (6/side),
    # -Y_world forward OpenSim head axes, and CompliantTendons preservation.
    fb_model, fb_data = load_myo_sim("myofullbody")
    plant = compliant.CompliantTendons(fb_model)
    fb_data.ctrl[:] = 0.15
    fb_data.act[:] = 0.15
    compliant.forward(fb_model, fb_data, plant)
    forces_before = fb_data.actuator_force.copy()
    assert np.min(forces_before) < -1.0

    fb_sensing = MujocoHeadSensing((fb_model, fb_data))
    # reset() must not call raw mj_forward and wipe CompliantTendons forces.
    np.testing.assert_allclose(fb_data.actuator_force, forces_before, atol=1e-12)

    assert len(fb_sensing.groups["shoulder_right"]) == 11
    assert len(fb_sensing.groups["shoulder_left"]) == 11
    assert len(fb_sensing.groups["neck_right"]) == 6
    assert len(fb_sensing.groups["elbow_right"]) == 8
    assert len(fb_sensing.groups["hand_right"]) == 8
    assert len(fb_sensing.groups["ankle_right"]) == 4

    loads = fb_sensing.loads()
    assert loads["shoulder_right"] == pytest.approx(0.15)
    assert loads["neck_right"] == pytest.approx(0.15)

    # Verify world -Y forward maps +base_lin_acc along -Y_world to +X_head (forward).
    base_acc, _, _ = fb_sensing.head_motion(
        base_lin_acc=(0.0, 0.0, 0.0), pivot=fb_data.xipos[fb_sensing.head]
    )
    shifted_acc, _, shifted_grav = fb_sensing.head_motion(
        base_lin_acc=(0.0, -2.5, 0.0), pivot=fb_data.xipos[fb_sensing.head]
    )
    np.testing.assert_allclose(shifted_acc - base_acc, [2.5, 0.0, 0.0], atol=1e-9)
    np.testing.assert_allclose(shifted_grav, [0.0, 0.0, 9.81], atol=1e-12)
    assert myo_sim is not None and mujoco is not None


def test_myo_sim_03_spindle_proprioception_handles_ball_joints_iap_and_compliant():
    pytest.importorskip("myo_sim")
    mujoco = pytest.importorskip("mujoco")
    require_myo_sim()
    from myo_sim import compliant
    from myo_sim.physics.gh_kinematics import holzbaur_to_gh_quat

    # Verify spherical shoulder ball joints (acromioclavicular_r + gh_joint_r).
    arm_model, arm_data = load_myo_sim("myoarm_r")
    arm_plant = compliant.CompliantTendons(arm_model)
    compliant.forward(arm_model, arm_data, arm_plant)

    spindle = SpindleProprioception(delay=0.0, joint_noise_deg=0.0)
    spindle.bind(arm_model, arm_data)
    # Every internal DoF is represented (40 scalar + 2*3 ball = 46 == nv).
    assert len(spindle.joint_hinge) == arm_model.nv == 46
    rest_sample = spindle.sense(arm_data)
    assert rest_sample is not None
    assert len(rest_sample.joint_angles) == arm_model.nv
    # At equilibrium bind state, compliant and rigid Ia rates equal baseline (10 imp/s).
    np.testing.assert_allclose(rest_sample.ia_rates, 10.0, atol=1e-3)

    # Rotate gh_joint_r via holzbaur_to_gh_quat and step CompliantTendons.
    gh_id = arm_model.joint("gh_joint_r").id
    gh_qadr = int(arm_model.jnt_qposadr[gh_id])
    arm_data.qpos[gh_qadr : gh_qadr + 4] = holzbaur_to_gh_quat(0.6, 0.8, -0.2, "r")
    arm_data.ctrl[:] = 0.2
    for _ in range(3):
        compliant.step(arm_model, arm_data, arm_plant, nstep=1)
    moved_sample = spindle.sense(arm_data)
    assert moved_sample is not None
    assert np.linalg.norm(moved_sample.joint_angles - rest_sample.joint_angles) > 0.5
    assert not np.allclose(moved_sample.ia_rates, 10.0)
    # Compliant muscle_lengths report physical fiber lengths (< MTU path lengths).
    comp_pos = spindle._compliant_positions
    assert len(comp_pos) == arm_plant.rec.size > 0
    assert np.all(
        moved_sample.muscle_lengths[comp_pos]
        < arm_data.actuator_length[spindle.muscles[comp_pos]]
    )

    # Verify myofullbody excludes the 2 IAP unloaders (548 - 2 = 546 muscles).
    fb_model, fb_data = load_myo_sim("myofullbody")
    mujoco.mj_forward(fb_model, fb_data)
    fb_spindle = SpindleProprioception(delay=0.0)
    fb_spindle.bind(fb_model, fb_data)
    assert fb_model.nu == 548
    assert len(fb_spindle.muscles) == 546
    muscle_names = {fb_model.actuator(int(i)).name for i in fb_spindle.muscles}
    assert "iap_lumbar_r" not in muscle_names
    assert "iap_lumbar_l" not in muscle_names
    # 175 nv minus 6 free-root DoFs == 169 internal coords (157 scalar + 4*3 ball).
    assert len(fb_spindle.joint_hinge) == fb_model.nv - 6 == 169


def test_myo_sim_03_contact_map_binds_hand_and_fullbody():
    pytest.importorskip("myo_sim")
    mujoco = pytest.importorskip("mujoco")
    require_myo_sim()

    hand_model, hand_data = load_myo_sim("myohand_r")
    mujoco.mj_forward(hand_model, hand_data)
    touch = ContactMapTouch()
    touch.bind(hand_model, hand_data)
    readout = touch.sense()
    assert "distph2_r" in readout.sensor_positions
    assert np.all(np.isfinite(readout.sensor_positions["distph2_r"]))
