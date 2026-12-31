import math
import subprocess
import sys
from types import SimpleNamespace

import numpy as np
import pytest

import embodied_human as eh
from embodied_human.vision import EyeModelVision, FoveatedVision


def test_eyemodel_registration_is_lazy_and_keeps_foveation_baseline():
    subprocess.run(
        [
            sys.executable,
            "-c",
            "import sys; sys.modules['vision'] = None; sys.modules['torch'] = None; "
            "import embodied_human as eh; "
            "config = eh.HumanConfig().replace('vision', 'eyemodel'); "
            "h = eh.build_human(config, seed=3); "
            "assert h.vision.params.cutoff(0.0) > 30; "
            "assert 'eyemodel' in eh.available('vision')['vision']",
        ],
        check=True,
    )
    rng = np.random.default_rng(5)
    img = (rng.random((40, 60, 3)) * 255).astype(np.uint8)
    eyemod = EyeModelVision()
    baseline = FoveatedVision()
    p_eye = eyemod.perceive(img, (20.0, 20.0), pixels_per_degree=10.0)
    p_base = baseline.perceive(img, (20.0, 20.0), pixels_per_degree=10.0)
    assert p_eye.image is not None and p_base.image is not None
    np.testing.assert_allclose(p_eye.image, p_base.image)
    assert all(row["citation"] for row in eyemod.params.provenance())


def test_missing_eyemodel_has_actionable_error(monkeypatch):
    def missing(name):
        raise ModuleNotFoundError("missing vision", name="vision")

    monkeypatch.setattr("embodied_human.vision.eyemodel.import_module", missing)
    with pytest.raises(ImportError, match="requirements-eyemodel.txt"):
        EyeModelVision().optical_mtf([2.0, 8.0])
    with pytest.raises(ImportError, match="requirements-eyemodel.txt"):
        EyeModelVision().retinal_response(np.zeros((8, 8, 3)))
    with pytest.raises(ImportError, match="requirements-eyemodel.txt"):
        EyeModelVision().l2_vergence_rotation([5.0, -20.0], vergence_deg=12.0)
    with pytest.raises(ImportError, match="requirements-eyemodel.txt"):
        EyeModelVision().partition_eye_head_gaze([35.0, 0.0])


def test_eyemodel_mocked_backend_units_and_errstate(monkeypatch):
    calls = []

    def load_navarro(accommodation_D=0.0):
        calls.append(("navarro", accommodation_D))
        return SimpleNamespace(accommodation=accommodation_D)

    def compute_mtf(eye, **kwargs):
        calls.append(("mtf", kwargs))
        np.seterr(all="ignore")
        return SimpleNamespace(
            spatial_freq_cpd=np.array([0.0, 10.0, 40.0]),
            mtf=np.array([1.0, 0.6, 0.1]),
        )

    def compute_psf_metrics(eye, **kwargs):
        calls.append(("psf", kwargs))
        return SimpleNamespace(ee50_um=3.5, ee80_um=7.2)

    modules = {
        "vision.optics.eye_model": SimpleNamespace(load_navarro=load_navarro),
        "vision.optics.mtf": SimpleNamespace(
            compute_mtf=compute_mtf,
            compute_psf_metrics=compute_psf_metrics,
        ),
    }
    monkeypatch.setattr(
        "embodied_human.vision.eyemodel.import_module", modules.__getitem__
    )
    before = np.geterr()
    res = EyeModelVision(
        pupil_diameter_mm=4.0, accommodation_diopters=2.0, diffraction="wave"
    ).optical_mtf([0.0, 5.0, 10.0], eccentricity_deg=12.0)
    assert np.geterr() == before
    np.testing.assert_allclose(res.mtf, [1.0, 0.8, 0.6])
    assert res.ee50_um == pytest.approx(3.5)
    assert res.ee80_um == pytest.approx(7.2)
    assert calls[0] == ("navarro", 2.0)
    assert calls[1][1]["pupil_radius_mm"] == pytest.approx(2.0)
    assert calls[2][1]["field_angle_deg"] == pytest.approx(12.0)


def test_eyemodel_mocked_ametropia_l2_and_eye_head_and_guards(monkeypatch):
    calls = []

    def load_navarro(**kwargs):
        calls.append(("navarro", kwargs))
        return SimpleNamespace(**kwargs)

    def compute_mtf(eye, **kwargs):
        return SimpleNamespace(
            spatial_freq_cpd=np.array([0.0, 10.0]),
            mtf=np.array([1.0, 0.2]),
        )

    def compute_psf_metrics(eye, **kwargs):
        return SimpleNamespace(ee50_um=8.0, ee80_um=16.0)

    def listings_vergence_rotation(off, **kwargs):
        calls.append(("l2", np.asarray(off, dtype=float).copy(), kwargs))
        np.seterr(all="ignore")
        return np.eye(3, dtype=float)

    class EyeHeadPartitionConfig:
        def __init__(self, **kwargs):
            self.kwargs = kwargs

    def partition_eye_head_gaze(gaze, cfg):
        calls.append(("partition", np.asarray(gaze, dtype=float).copy(), cfg.kwargs))
        g = np.asarray(gaze, dtype=float)
        return 0.4 * g, 0.6 * g

    modules = {
        "vision.optics.eye_model": SimpleNamespace(load_navarro=load_navarro),
        "vision.optics.mtf": SimpleNamespace(
            compute_mtf=compute_mtf,
            compute_psf_metrics=compute_psf_metrics,
        ),
        "vision.oculomotor": SimpleNamespace(
            listings_vergence_rotation=listings_vergence_rotation,
            EyeHeadPartitionConfig=EyeHeadPartitionConfig,
            partition_eye_head_gaze=partition_eye_head_gaze,
        ),
    }
    monkeypatch.setattr(
        "embodied_human.vision.eyemodel.import_module", modules.__getitem__
    )

    before = np.geterr()
    vis = EyeModelVision(accommodation_diopters=1.0, refractive_error_diopters=-2.5)
    vis.optical_mtf([4.0])
    rot = vis.l2_vergence_rotation([5.0, -20.0], vergence_deg=12.0, eye_side="left")
    part = vis.partition_eye_head_gaze(
        [[30.0, 0.0]], eye_only_range_deg=15.0, head_gain=0.8
    )
    assert np.geterr() == before
    assert calls[0] == ("navarro", {"accommodation_D": 1.0, "refractive_error_D": -2.5})
    assert calls[1][0] == "l2"
    assert calls[1][2] == {
        "vergence_deg": 12.0,
        "eye_side": "left",
        "l2_shear": 0.25,
    }
    np.testing.assert_allclose(rot, np.eye(3))
    assert calls[2][0] == "partition"
    assert calls[2][2]["eye_only_range_deg"] == pytest.approx(15.0)
    assert calls[2][2]["head_gain"] == pytest.approx(0.8)
    np.testing.assert_allclose(
        part.eye_in_head_deg + part.head_angles_deg, part.total_gaze_deg
    )

    with pytest.raises(ValueError):
        vis.l2_vergence_rotation([0.0], vergence_deg=5.0)
    with pytest.raises(ValueError):
        vis.l2_vergence_rotation([0.0, 0.0], vergence_deg=True)
    with pytest.raises(ValueError):
        vis.l2_vergence_rotation([0.0, 0.0], vergence_deg=5.0, eye_side="center")
    with pytest.raises(ValueError):
        vis.l2_vergence_rotation([0.0, 0.0], vergence_deg=5.0, l2_shear=-0.1)
    with pytest.raises(ValueError):
        vis.partition_eye_head_gaze([30.0])
    with pytest.raises(ValueError):
        vis.partition_eye_head_gaze([30.0, 0.0], head_gain=1.5)
    with pytest.raises(ValueError):
        vis.partition_eye_head_gaze([30.0, 0.0], softness_deg=0.0)
    with pytest.raises(ValueError):
        vis.partition_eye_head_gaze([30.0, 0.0], max_eye_in_head_deg=-5.0)


@pytest.mark.parametrize(
    "params",
    [
        {"fov_deg": 0},
        {"fov_deg": math.nan},
        {"fov_deg": True},
        {"pupil_diameter_mm": -1.0},
        {"wavelength_nm": math.inf},
        {"display_luminance_cd_m2": 0.0},
        {"accommodation_diopters": -0.5},
        {"accommodation_diopters": True},
        {"refractive_error_diopters": math.nan},
        {"refractive_error_diopters": True},
        {"diffraction": "airy"},
        {"rgc_density_calibration": "invalid"},
        {"subunit_mode": "relu"},
        {"cone_seed": -1},
        {"cone_seed": True},
        {"max_rgc_per_pathway": 0},
        {"max_rgc_per_pathway": False},
    ],
)
def test_eyemodel_rejects_invalid_protocol(params):
    with pytest.raises(ValueError):
        EyeModelVision(**params)


@pytest.mark.parametrize(
    "freqs,ecc",
    [
        ([], 0.0),
        ([-1.0, 4.0], 0.0),
        ([math.nan], 0.0),
        ([[1.0, 2.0]], 0.0),
        ([4.0], -1.0),
        ([4.0], math.inf),
        ([4.0], True),
    ],
)
def test_eyemodel_rejects_invalid_mtf_queries(freqs, ecc):
    with pytest.raises(ValueError):
        EyeModelVision().optical_mtf(freqs, eccentricity_deg=ecc)


@pytest.mark.parametrize(
    "image,distance",
    [
        (np.zeros((1, 4, 3)), 1000.0),
        (np.zeros((4, 4, 4)), 1000.0),
        (np.zeros((4, 4), dtype=bool), 1000.0),
        (np.full((4, 4, 3), -0.1), 1000.0),
        (np.full((4, 4, 3), 1.2), 1000.0),
        (np.full((4, 4, 3), math.nan), 1000.0),
        (np.zeros((4, 4, 3)), 0.0),
        (np.zeros((4, 4, 3)), math.inf),
        (np.zeros((4, 4, 3)), True),
    ],
)
def test_eyemodel_rejects_invalid_retinal_stimuli(image, distance):
    with pytest.raises(ValueError):
        EyeModelVision().retinal_response(image, distance_mm=distance)


def test_real_eyemodel_mtf_and_retinal_rates_repeat_and_preserve_rng():
    pytest.importorskip("vision")
    vis = eh.create("vision", "eyemodel", fov_deg=3.0, max_rgc_per_pathway=64)
    assert isinstance(vis, EyeModelVision)

    before = np.random.get_state()
    mtf_a = vis.optical_mtf([2.0, 10.0, 30.0])
    mtf_b = vis.optical_mtf([2.0, 10.0, 30.0])
    assert mtf_a.mtf[0] > mtf_a.mtf[1] > mtf_a.mtf[2] > 0.0
    np.testing.assert_equal(mtf_a.mtf, mtf_b.mtf)

    stim = np.zeros((16, 16, 3), dtype=np.float64)
    stim[:, 8:] = 0.85
    r1 = vis.retinal_response(stim, distance_mm=1000.0)
    r2 = vis.retinal_response(stim, distance_mm=1000.0)
    after = np.random.get_state()

    assert r1.cone_excitations.size > 50
    assert set(r1.rgc_rates) == {
        "midget_on",
        "midget_off",
        "parasol_on",
        "parasol_off",
        "bistratified",
    }
    np.testing.assert_equal(r1.cone_excitations, r2.cone_excitations)
    for k in r1.rgc_rates:
        np.testing.assert_equal(r1.rgc_rates[k], r2.rgc_rates[k])
    for a, b in zip(before, after):
        np.testing.assert_equal(a, b)


def test_real_eyemodel_ametropia_subunits_l2_torsion_and_eye_head_partition():
    pytest.importorskip("vision")
    vis_emm = EyeModelVision(
        fov_deg=3.0,
        accommodation_diopters=0.0,
        refractive_error_diopters=0.0,
        max_rgc_per_pathway=64,
    )
    vis_myo = EyeModelVision(
        fov_deg=3.0,
        accommodation_diopters=0.0,
        refractive_error_diopters=-2.0,
        rgc_density_calibration="matched_curcio",
        subunit_mode="half_wave",
        max_rgc_per_pathway=64,
    )
    mtf_emm = vis_emm.optical_mtf([8.0])
    mtf_myo = vis_myo.optical_mtf([8.0])
    assert mtf_myo.mtf[0] < 0.25 * mtf_emm.mtf[0]

    stim = np.zeros((16, 16, 3), dtype=np.float64)
    stim[:, 8:] = 0.85
    r_sub = vis_myo.retinal_response(stim, distance_mm=1000.0)
    assert r_sub.cone_excitations.size > 50
    assert np.all(np.isfinite(r_sub.rgc_rates["parasol_on"]))

    # Binocular L2 vergence-torsion (Mok et al. 1992).
    r0 = vis_emm.l2_vergence_rotation([5.0, -25.0], vergence_deg=0.0, eye_side="right")
    r_r = vis_emm.l2_vergence_rotation(
        [5.0, -25.0], vergence_deg=16.0, eye_side="right"
    )
    r_l = vis_emm.l2_vergence_rotation([5.0, -25.0], vergence_deg=16.0, eye_side="left")
    los0 = r0 @ np.array([0.0, 0.0, -1.0])
    np.testing.assert_allclose(r_r @ np.array([0.0, 0.0, -1.0]), los0, atol=1e-12)
    np.testing.assert_allclose(r_l @ np.array([0.0, 0.0, -1.0]), los0, atol=1e-12)
    y_axis = np.array([0.0, 1.0, 0.0])
    assert (r_r @ y_axis)[0] - (r0 @ y_axis)[0] > 0.0
    assert (r_l @ y_axis)[0] - (r0 @ y_axis)[0] < 0.0

    # Stahl (1999) eye-head gaze amplitude partitioning.
    targets = np.array([[8.0, 0.0], [35.0, 0.0], [80.0, 0.0]], dtype=np.float64)
    part = vis_emm.partition_eye_head_gaze(targets)
    np.testing.assert_allclose(
        part.eye_in_head_deg + part.head_angles_deg, targets, atol=1e-12
    )
    assert part.head_angles_deg[0, 0] < 0.5
    assert part.head_angles_deg[1, 0] > 10.0
    assert float(np.linalg.norm(part.eye_in_head_deg[2])) <= 45.0 + 1e-9

    with pytest.raises(ValueError):
        vis_emm.l2_vergence_rotation([0.0], vergence_deg=5.0)
    with pytest.raises(ValueError):
        vis_emm.l2_vergence_rotation([0.0, 0.0], vergence_deg=5.0, eye_side="center")
    with pytest.raises(ValueError):
        vis_emm.partition_eye_head_gaze([30.0, 0.0], head_gain=1.5)
