"""Proprioception from a MuJoCo musculoskeletal model.

Muscle spindle Ia afferents fire at

    f = 4.3 |v|^0.6 sign(v) + 2 d + r0   impulses/s,

with stretch velocity ``v`` in mm/s and stretch ``d`` in mm from the
reference length (Prochazka and Gorassini, 1998; fitted to cat hamstring;
r0 = 10 imp/s for human wrist muscles per Malik et al., 2016). Joint angles
are sensed with Gaussian error and all signals arrive after the
short-latency reflex delay.
"""

from __future__ import annotations

import math
from collections import deque
from dataclasses import dataclass
from typing import Any, ClassVar

import numpy as np
from numpy.typing import NDArray

from ._myo_sim import ensure_supported_myo_sim_if_loaded
from .core import Module, Parameters, Source, register


@dataclass(frozen=True)
class SpindleParameters(Parameters):
    """Spindle rate model, joint position sense and delay."""

    velocity_gain: float = 4.3
    velocity_exponent: float = 0.6
    length_gain: float = 2.0
    baseline: float = 10.0
    joint_noise_deg: float = 3.0
    delay: float = 0.025

    SOURCES: ClassVar = {
        "velocity_gain": Source(
            "Prochazka & Gorassini (1998)",
            "https://doi.org/10.1111/j.1469-7793.1998.277bu.x",
            "fitted",
            "cat hamstring Ia afferents during treadmill walking",
        ),
        "velocity_exponent": Source(
            "Prochazka & Gorassini (1998)",
            "https://doi.org/10.1111/j.1469-7793.1998.277bu.x",
            "fitted",
        ),
        "length_gain": Source(
            "Prochazka & Gorassini (1998)",
            "https://doi.org/10.1111/j.1469-7793.1998.277bu.x",
            "fitted",
        ),
        "baseline": Source(
            "Malik, Jabakhanji & Jones (2016)",
            "https://doi.org/10.3389/fncom.2015.00154",
            "fitted",
            "human wrist; 82 imp/s for cat",
        ),
        "joint_noise_deg": Source(
            "Talis & Levik (2016)",
            "https://doi.org/10.3389/fnins.2016.00520",
            "assumed",
            "Gaussian sensory SD chosen as 3 deg. The source reports elbow "
            "contralateral matching absolute error; it does not identify this SD.",
        ),
        "delay": Source(
            "Pruszynski, Kurtzer, Lillicrap & Scott (2009)",
            "https://doi.org/10.1152/jn.00085.2009",
            "assumed",
            "buffer delay chosen within the 20-45 ms stretch response range; "
            "reflex latency does not isolate sensory transmission delay",
        ),
    }


@dataclass(frozen=True)
class ProprioceptiveSample:
    """Delayed proprioceptive signals.

    Attributes:
        time: Time the signals arrive, s.
        sensed_time: Time the body was in this state, s.
        ia_rates: Ia firing rate per muscle, imp/s.
        joint_angles: Sensed hinge, slide and 3-DoF ball joint coordinates (noisy).
        muscle_lengths: Muscle-tendon or compliant fibre lengths, m.
        muscle_forces: Actuator forces, N.
    """

    time: float
    sensed_time: float
    ia_rates: NDArray[np.float64]
    joint_angles: NDArray[np.float64]
    muscle_lengths: NDArray[np.float64]
    muscle_forces: NDArray[np.float64]


class Proprioception(Module):
    """Category ``proprioception``: sense the body's own state."""

    category = "proprioception"

    def bind(self, model: Any, data: Any) -> None:
        """Resolve muscles and joints; take the current state as reference."""
        raise NotImplementedError

    def sense(self, data: Any) -> ProprioceptiveSample | None:
        """Record the current state and return the delayed sample."""
        raise NotImplementedError


@register("proprioception", "spindle")
class SpindleProprioception(Proprioception):
    """Ia spindle rates, noisy joint position sense and a fixed delay."""

    def __init__(self, **params: float) -> None:
        super().__init__()
        self.params = SpindleParameters(**params)
        self._model: Any = None
        self.reset()

    def reset(self, rng: np.random.Generator | None = None) -> None:
        super().reset(rng)
        self._buffer: deque[ProprioceptiveSample] = deque()

    def bind(self, model: Any, data: Any) -> None:
        import mujoco

        ensure_supported_myo_sim_if_loaded()
        self._mujoco = mujoco
        self._model = model
        self.muscles = np.asarray(
            [
                i
                for i in range(model.nu)
                if int(model.actuator_dyntype[i]) == int(mujoco.mjtDyn.mjDYN_MUSCLE)
                and not (model.actuator(i).name or "").startswith("iap_")
            ],
            dtype=int,
        )
        hinge = int(mujoco.mjtJoint.mjJNT_HINGE)
        slide = int(mujoco.mjtJoint.mjJNT_SLIDE)
        ball = int(mujoco.mjtJoint.mjJNT_BALL)
        self._joint_specs: list[tuple[str, int]] = []
        noise_mask: list[bool] = []
        for j in range(model.njnt):
            jtype = int(model.jnt_type[j])
            adr = int(model.jnt_qposadr[j])
            if jtype == hinge:
                self._joint_specs.append(("scalar", adr))
                noise_mask.append(True)
            elif jtype == slide:
                self._joint_specs.append(("scalar", adr))
                noise_mask.append(False)
            elif jtype == ball:
                self._joint_specs.append(("ball", adr))
                noise_mask.extend((True, True, True))
        self.joint_qpos = np.asarray(
            [adr for kind, adr in self._joint_specs if kind == "scalar"], dtype=int
        )
        self.joint_hinge = np.asarray(noise_mask, dtype=bool)
        self.reference = np.asarray(
            data.actuator_length[self.muscles], dtype=float
        ).copy()

        # Detect myo_sim >= 0.3 series-elastic compliant tendon records (KIND_DGF = 1).
        self._compliant_rec: Any = None
        self._compliant_positions = np.zeros(0, dtype=int)
        self._compliant_slots = np.zeros(0, dtype=int)
        self._fiber_reference = np.zeros(0, dtype=float)
        if model.nuser_actuator >= 11:
            all_compliant = np.flatnonzero(model.actuator_user[:, 0] == 1.0)
            if len(all_compliant) > 0 and model.nuserdata >= 3 * len(all_compliant):
                slot_by_act = {int(aid): k for k, aid in enumerate(all_compliant)}
                pos_list = [
                    idx
                    for idx, aid in enumerate(self.muscles)
                    if int(aid) in slot_by_act
                ]
                if pos_list:
                    self._compliant_positions = np.asarray(pos_list, dtype=int)
                    self._compliant_slots = np.asarray(
                        [slot_by_act[int(self.muscles[p])] for p in pos_list],
                        dtype=int,
                    )
                    try:
                        from myo_sim.compliant.plant import (
                            equilibrium_fiber_length,
                            records,
                        )

                        rec = records(model)
                        self._compliant_rec = rec
                        n_all = rec.size
                        if np.all(data.userdata[:n_all] > 0.0):
                            ln0 = np.asarray(
                                data.userdata[self._compliant_slots], dtype=float
                            )
                        else:
                            act0 = (
                                np.asarray(data.act[rec.act_adr], dtype=float)
                                if model.na
                                else np.zeros(n_all, dtype=float)
                            )
                            ln_all = equilibrium_fiber_length(
                                rec,
                                np.asarray(
                                    data.actuator_length[rec.actuator], dtype=float
                                ),
                                act0,
                            )
                            ln0 = np.asarray(ln_all[self._compliant_slots], dtype=float)
                        lopt = np.asarray(rec.lopt[self._compliant_slots], dtype=float)
                        self._fiber_reference = (ln0 * lopt).copy()
                    except ImportError:
                        self._compliant_rec = None
        self.reset(self.rng)

    def ia_rates(
        self, length: NDArray[np.float64], velocity: NDArray[np.float64]
    ) -> NDArray[np.float64]:
        """Ia rates for lengths and velocities in metres and m/s."""
        p = self.params
        stretch_mm = 1000.0 * (length - self.reference)
        speed_mm = 1000.0 * velocity
        rate = (
            p.velocity_gain
            * np.sign(speed_mm)
            * np.abs(speed_mm) ** p.velocity_exponent
            + p.length_gain * stretch_mm
            + p.baseline
        )
        return np.maximum(rate, 0.0)

    def _joint_coordinates(self, data: Any) -> NDArray[np.float64]:
        if not self._joint_specs:
            return np.zeros(0, dtype=float)
        if all(kind == "scalar" for kind, _ in self._joint_specs):
            return np.asarray(data.qpos[self.joint_qpos], dtype=float).copy()
        out = np.empty(len(self.joint_hinge), dtype=float)
        rotvec = np.zeros(3, dtype=float)
        cursor = 0
        for kind, adr in self._joint_specs:
            if kind == "scalar":
                out[cursor] = float(data.qpos[adr])
                cursor += 1
            else:
                self._mujoco.mju_subQuat(
                    rotvec,
                    data.qpos[adr : adr + 4],
                    self._model.qpos0[adr : adr + 4],
                )
                out[cursor : cursor + 3] = rotvec
                cursor += 3
        return out

    def _muscle_kinematics(
        self, data: Any
    ) -> tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64]]:
        mtu_len = np.asarray(data.actuator_length[self.muscles], dtype=float).copy()
        mtu_vel = np.asarray(data.actuator_velocity[self.muscles], dtype=float).copy()
        rec = self._compliant_rec
        if rec is None or len(self._compliant_slots) == 0:
            return mtu_len, mtu_vel, mtu_len
        n_all = int(rec.size)
        if n_all == 0 or not np.all(data.userdata[:n_all] > 0.0):
            return mtu_len, mtu_vel, mtu_len
        from myo_sim.compliant.plant import fiber_derivative

        ln_all = np.asarray(data.userdata[:n_all], dtype=float)
        act_all = (
            np.asarray(data.act[rec.act_adr], dtype=float)
            if self._model.na
            else np.zeros(n_all, dtype=float)
        )
        _, dln_dt_all = fiber_derivative(
            rec,
            ln_all,
            np.asarray(data.actuator_length[rec.actuator], dtype=float),
            act_all,
        )
        slots = self._compliant_slots
        pos = self._compliant_positions
        lopt = np.asarray(rec.lopt[slots], dtype=float)
        fiber_len = ln_all[slots] * lopt
        fiber_vel = np.asarray(dln_dt_all[slots], dtype=float) * lopt
        ia_len = mtu_len.copy()
        ia_len[pos] = self.reference[pos] + (fiber_len - self._fiber_reference)
        reported_len = mtu_len.copy()
        reported_len[pos] = fiber_len
        eff_vel = mtu_vel.copy()
        eff_vel[pos] = fiber_vel
        return ia_len, eff_vel, reported_len

    def sense(self, data: Any) -> ProprioceptiveSample | None:
        if self._model is None:
            raise RuntimeError("bind the proprioception module to a model first")
        time = float(data.time)
        noise = np.where(
            self.joint_hinge, math.radians(self.params.joint_noise_deg), 0.0
        )
        ia_len, eff_vel, reported_len = self._muscle_kinematics(data)
        coords = self._joint_coordinates(data)
        sample = ProprioceptiveSample(
            time + self.params.delay,
            time,
            self.ia_rates(ia_len, eff_vel),
            coords + noise * self.rng.standard_normal(len(coords)),
            reported_len,
            np.asarray(data.actuator_force[self.muscles], dtype=float).copy(),
        )
        self._buffer.append(sample)
        latest = None
        while self._buffer and self._buffer[0].time <= time + 1e-12:
            latest = self._buffer.popleft()
        return latest
