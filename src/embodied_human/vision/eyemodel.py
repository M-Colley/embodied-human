"""Optional schematic-eye optics and retinal ganglion cell encoding via eyemodel."""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from importlib import import_module
from typing import Any, ClassVar

import numpy as np
from numpy.typing import NDArray

from ..core import Source, register
from .foveation import FoveatedVision, FoveationParameters

_EYEMODEL_SOURCE = (
    "https://github.com/tlangerak/eyemodel/blob/"
    "045eacba79c40ef5a96a550695fe61c30f2c2fe5/"
)

_DIFFRACTION_MODES = ("wave", "hurb", "none")


@dataclass(frozen=True)
class EyeModelParameters(FoveationParameters):
    """Geisler-Perry foveation baseline plus deterministic eyemodel protocol settings.

    ``perceive`` continues to execute the inherited Geisler and Perry (1998)
    contrast-threshold pyramid. Only ``optical_mtf`` and ``retinal_response``
    invoke the optional ``vision`` (``eyemodel``) package.
    """

    fov_deg: float = 4.0
    accommodation_diopters: float = 1.0
    pupil_diameter_mm: float = 3.0
    wavelength_nm: float = 550.0
    diffraction: str = "wave"
    display_luminance_cd_m2: float = 100.0
    cone_seed: int = 0
    max_rgc_per_pathway: int = 256

    SOURCES: ClassVar = {
        **FoveationParameters.SOURCES,
        "fov_deg": Source(
            "Experimental retinal patch diameter",
            None,
            "assumed",
            "degrees; protocol field size, not a human constant",
        ),
        "accommodation_diopters": Source(
            "Navarro, Santamaria & Bescos (1985), J. Opt. Soc. Am. A 2(8):1273-1281",
            "https://doi.org/10.1364/JOSAA.2.001273",
            "assumed",
            "1 D default focus (1 m); surface equations in upstream follow Navarro",
        ),
        "pupil_diameter_mm": Source(
            "Experimental pupil aperture setting",
            None,
            "assumed",
            "mm; fixed entrance protocol diameter, not a dynamic reflex fit",
        ),
        "wavelength_nm": Source(
            "Photopic reference wavelength convention",
            None,
            "assumed",
            "nm; monochromatic reference wavelength for MTF queries",
        ),
        "diffraction": Source(
            "Soummer et al. (2007), Opt. Express 15(24):15935-15951",
            "https://doi.org/10.1364/OE.15.0015935",
            "assumed",
            "wave selects Fraunhofer exit-pupil diffraction in upstream",
        ),
        "display_luminance_cd_m2": Source(
            "Reference display white luminance",
            None,
            "assumed",
            "cd/m^2; assumed stimulus peak luminance when uncalibrated",
        ),
        "cone_seed": Source(
            "Deterministic mosaic placement convention",
            None,
            "assumed",
            "fixed jittered-hexagonal seed so trials repeat deterministically",
        ),
        "max_rgc_per_pathway": Source(
            "Subsampling cap for retinal ganglion pathways",
            _EYEMODEL_SOURCE + "src/vision/retina/rgc.py",
            "assumed",
            "maximum cells per pathway per trial, not anatomical total count",
        ),
    }


@dataclass(frozen=True)
class OpticalMTF:
    """Radially averaged optical MTF and encircled-energy spot radii."""

    frequencies_cpd: NDArray[np.float64]
    mtf: NDArray[np.float64]
    ee50_um: float
    ee80_um: float


@dataclass(frozen=True)
class RetinalResponse:
    """Single-frame cone isomerisations (R*/s) and RGC pathway outputs."""

    cone_excitations: NDArray[np.float64]
    cone_types: NDArray[np.int64]
    cone_positions_deg: NDArray[np.float64]
    rgc_rates: dict[str, NDArray[np.float64]]
    fov_deg: float


def _import_eyemodel(name: str) -> Any:
    try:
        return import_module(name)
    except ModuleNotFoundError as exc:
        root = (exc.name or "").split(".")[0]
        if root not in ("vision", "torch", "warp", "h5py"):
            raise
        raise ImportError(
            "EyeModelVision optical and retinal evaluations require the optional "
            "dependency: from a source checkout or sdist, run "
            "python -m pip install -r requirements-eyemodel.txt "
            "(see docs/eyemodel.md)"
        ) from exc


def _srgb_to_linear(srgb: NDArray[np.float64]) -> NDArray[np.float64]:
    return np.where(
        srgb <= 0.04045,
        srgb / 12.92,
        np.power((srgb + 0.055) / 1.055, 2.4),
    )


@register("vision", "eyemodel")
class EyeModelVision(FoveatedVision):
    """Geisler-Perry foveation with an optional Navarro-eye and RGC pathway.

    ``perceive`` retains the baseline multiresolution contrast-threshold model.
    Only ``optical_mtf`` and ``retinal_response`` invoke ``eyemodel``; there is
    no fitted decoder from RGC outputs to task-level object or lane perception.
    Importing or constructing this module does not import ``vision`` or PyTorch.
    """

    params: EyeModelParameters

    def __init__(self, **params: Any) -> None:
        super().__init__(
            **{
                key: value
                for key, value in params.items()
                if key in FoveationParameters.SOURCES
            }
        )
        self.params = EyeModelParameters(**params)
        p = self.params
        for field_name in (
            "fov_deg",
            "pupil_diameter_mm",
            "wavelength_nm",
            "display_luminance_cd_m2",
        ):
            val = getattr(p, field_name)
            if isinstance(val, bool) or not math.isfinite(val) or val <= 0:
                raise ValueError(f"{field_name} must be finite and positive")
        if (
            isinstance(p.accommodation_diopters, bool)
            or not math.isfinite(p.accommodation_diopters)
            or p.accommodation_diopters < 0
        ):
            raise ValueError(
                "accommodation_diopters must be finite and non-negative"
            )
        if p.diffraction not in _DIFFRACTION_MODES:
            raise ValueError(
                "diffraction must be 'wave', 'hurb' or 'none'"
            )
        if (
            isinstance(p.cone_seed, bool)
            or not isinstance(p.cone_seed, int)
            or p.cone_seed < 0
        ):
            raise ValueError("cone_seed must be a non-negative integer")
        if (
            isinstance(p.max_rgc_per_pathway, bool)
            or not isinstance(p.max_rgc_per_pathway, int)
            or p.max_rgc_per_pathway <= 0
        ):
            raise ValueError("max_rgc_per_pathway must be a positive integer")

    def optical_mtf(
        self,
        frequencies_cpd: NDArray[np.floating[Any]] | Sequence[float],
        *,
        eccentricity_deg: float = 0.0,
    ) -> OpticalMTF:
        """Evaluate radial optical MTF and PSF encircled-energy spot radii."""
        freqs = np.asarray(frequencies_cpd, dtype=float)
        if (
            freqs.ndim != 1
            or freqs.size == 0
            or not np.isfinite(freqs).all()
            or (freqs < 0).any()
        ):
            raise ValueError(
                "frequencies_cpd must be a finite non-negative 1-D array"
            )
        if (
            isinstance(eccentricity_deg, bool)
            or not math.isfinite(eccentricity_deg)
            or eccentricity_deg < 0
        ):
            raise ValueError("eccentricity_deg must be finite and non-negative")

        p = self.params
        pupil_r = 0.5 * p.pupil_diameter_mm
        with np.errstate():
            eye_mod = _import_eyemodel("vision.optics.eye_model")
            mtf_mod = _import_eyemodel("vision.optics.mtf")
            eye = eye_mod.load_navarro(accommodation_D=p.accommodation_diopters)
            mtf_res = mtf_mod.compute_mtf(
                eye,
                pupil_radius_mm=pupil_r,
                wavelength_nm=p.wavelength_nm,
                seed=p.cone_seed,
                device="cpu",
                diffraction=p.diffraction,
            )
            psf_metrics = mtf_mod.compute_psf_metrics(
                eye,
                pupil_radius_mm=pupil_r,
                wavelength_nm=p.wavelength_nm,
                seed=p.cone_seed,
                field_angle_deg=float(eccentricity_deg),
                device="cpu",
                diffraction=p.diffraction,
            )
            src_f = np.asarray(mtf_res.spatial_freq_cpd, dtype=float)
            src_m = np.asarray(mtf_res.mtf, dtype=float)
            interp_mtf = np.interp(freqs, src_f, src_m, left=1.0, right=0.0)

        return OpticalMTF(
            frequencies_cpd=np.array(freqs, dtype=float, copy=True),
            mtf=np.array(interp_mtf, dtype=float, copy=True),
            ee50_um=float(psf_metrics.ee50_um),
            ee80_um=float(psf_metrics.ee80_um),
        )

    def retinal_response(
        self,
        image: NDArray[np.generic],
        *,
        distance_mm: float = 1000.0,
    ) -> RetinalResponse:
        """Project an sRGB stimulus image onto the Navarro eye and RGC mosaic.

        ``image`` is an ``(H, W)`` or ``(H, W, 3)`` array in ``[0, 1]`` (float)
        or ``[0, 255]`` (``uint8``), placed at ``distance_mm`` along the optical
        axis and subtending ``params.fov_deg`` horizontally. Noise is disabled
        and seeds are fixed so trials repeat without touching global RNG state.
        """
        if (
            isinstance(distance_mm, bool)
            or not math.isfinite(distance_mm)
            or distance_mm <= 0
        ):
            raise ValueError("distance_mm must be finite and positive")

        raw = np.asarray(image)
        if raw.ndim not in (2, 3) or raw.shape[0] < 2 or raw.shape[1] < 2:
            raise ValueError("image must have shape (H, W) or (H, W, 3) with H, W >= 2")
        if raw.ndim == 3 and raw.shape[2] != 3:
            raise ValueError("3-D image must have 3 colour channels")
        if raw.dtype == np.bool_:
            raise ValueError("image dtype must be numeric, not bool")

        if raw.dtype == np.uint8:
            srgb = raw.astype(float) / 255.0
        else:
            srgb = raw.astype(float)
            if not np.isfinite(srgb).all() or (srgb < 0).any() or (srgb > 1).any():
                raise ValueError("float image values must be finite and in [0, 1]")
        if srgb.ndim == 2:
            srgb = np.repeat(srgb[:, :, None], 3, axis=2)

        p = self.params
        with np.errstate():
            eye_mod = _import_eyemodel("vision.optics.eye_model")
            mosaic_mod = _import_eyemodel("vision.retina.mosaic")
            rgc_mod = _import_eyemodel("vision.retina.rgc")
            geom_mod = _import_eyemodel("vision.scene.geometry")
            render_mod = _import_eyemodel("vision.scene.render")
            upsample_mod = _import_eyemodel("vision.scene.spectral_upsampling")
            torch_mod = _import_eyemodel("torch")

            lin = np.clip(_srgb_to_linear(srgb), 0.0, 1.0)
            gh, gw = lin.shape[:2]
            half_w = float(distance_mm) * math.tan(math.radians(0.5 * p.fov_deg))
            half_h = half_w * (gh / gw)
            xs = np.linspace(-half_w, half_w, gw + 1, dtype=np.float32)
            ys = np.linspace(half_h, -half_h, gh + 1, dtype=np.float32)
            xx, yy = np.meshgrid(xs, ys)
            nv_x = gw + 1
            vertices = np.column_stack(
                [
                    xx.ravel(),
                    yy.ravel(),
                    np.full(xx.size, -float(distance_mm), dtype=np.float32),
                ]
            )
            rows, cols = np.meshgrid(
                np.arange(gh, dtype=np.int32),
                np.arange(gw, dtype=np.int32),
                indexing="ij",
            )
            i00 = (rows * nv_x + cols).ravel()
            i10 = i00 + 1
            i01 = i00 + nv_x
            i11 = i01 + 1
            indices = np.empty((2 * gh * gw, 3), dtype=np.int32)
            indices[0::2] = np.stack([i00, i01, i11], axis=1)
            indices[1::2] = np.stack([i00, i11, i10], axis=1)

            face_rgb = np.repeat(lin.reshape(-1, 3), 2, axis=0).astype(np.float32)
            wl_nm = np.linspace(400.0, 700.0, 16, dtype=np.float64)
            face_spec = upsample_mod.rgb_to_spectrum_smits(face_rgb, wl_nm)
            face_luma = (
                0.2126 * face_rgb[:, 0]
                + 0.7152 * face_rgb[:, 1]
                + 0.0722 * face_rgb[:, 2]
            ).astype(np.float32)
            ambient = float(
                geom_mod.luminance_to_spectral_radiance(p.display_luminance_cd_m2)
            )
            scene = geom_mod.Scene(
                vertices=vertices,
                indices=indices.ravel(),
                face_albedos=face_luma,
                light_dir=np.array([0.0, 0.0, 1.0], dtype=np.float32),
                light_intensity=0.0,
                ambient=ambient,
                face_spectral_albedos=face_spec,
                albedo_wavelengths_nm=wl_nm.astype(np.float32),
                face_colors_rgb=face_rgb,
                nominal_luminance_cd_m2=p.display_luminance_cd_m2,
            )

            eye = eye_mod.load_navarro(accommodation_D=p.accommodation_diopters)
            mosaic = mosaic_mod.generate_mosaic(
                eye, fov_deg=p.fov_deg, seed=p.cone_seed
            )
            rendered = render_mod.render_spectral_batched(
                eye,
                scene,
                mosaic,
                pupil_radius_mm=0.5 * p.pupil_diameter_mm,
                n_rays_per_cone=4,
                hero_wavelengths=4,
                device="cpu",
                seed=p.cone_seed,
                hurb_enabled=(p.diffraction != "none"),
                return_torch=True,
            )
            exc_t = rendered.as_torch().to(dtype=torch_mod.float32, device="cpu")
            xy_t, ecc_t, ct_t = rgc_mod.mosaic_positions_deg(mosaic, eye)
            rgc = rgc_mod.RGCLayer(
                xy_t,
                ecc_t,
                ct_t,
                max_rgc_per_pathway=p.max_rgc_per_pathway,
                device="cpu",
            )
            rgc_out = rgc(exc_t)

        rates = {
            name: np.array(val.detach().cpu().numpy(), dtype=float, copy=True)
            for name, val in rgc_out.items()
        }
        return RetinalResponse(
            cone_excitations=np.array(
                exc_t.detach().cpu().numpy(), dtype=float, copy=True
            ),
            cone_types=np.array(
                ct_t.detach().cpu().numpy(), dtype=np.int64, copy=True
            ),
            cone_positions_deg=np.array(
                xy_t.detach().cpu().numpy(), dtype=float, copy=True
            ),
            rgc_rates=rates,
            fov_deg=p.fov_deg,
        )
