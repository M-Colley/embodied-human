# Eyemodel schematic-eye and retinal integration

The optional `eyemodel` implementation adds the [`tlangerak/eyemodel`](https://github.com/tlangerak/eyemodel) four-surface Navarro schematic eye, Fraunhofer wave-optics MTF/PSF evaluation, Curcio cone mosaic, and ON/OFF midget, parasol and small-bistratified retinal ganglion cell (RGC) pathways to the `vision` category. Upstream's [MIT licence](https://github.com/tlangerak/eyemodel/blob/045eacba79c40ef5a96a550695fe61c30f2c2fe5/LICENSE) and [package metadata](https://github.com/tlangerak/eyemodel/blob/045eacba79c40ef5a96a550695fe61c30f2c2fe5/pyproject.toml) were verified at revision `045eacba79c40ef5a96a550695fe61c30f2c2fe5`. The integration invokes the installed `vision` package; it does not vendor its implementation or change this package's licence. Upstream requires Python 3.11 or newer.

From a source checkout or unpacked source distribution on Python 3.11+, install this package and the pinned `eyemodel` revision:

```sh
python -m pip install -e .
python -m pip install -r requirements-eyemodel.txt
```

`eyemodel` is not currently distributed on PyPI, and while `tlangerak/eyemodel` remains private, cloning it requires Git credentials with read access to that repository (in hosted CI, the optional live check runs when `EYEMODEL_TOKEN` is configured and is skipped otherwise). `requirements-eyemodel.txt` pins Git revision `045eacba79c40ef5a96a550695fe61c30f2c2fe5`. Core imports and the default human continue to require only NumPy and SciPy. Keeping the direct Git reference in a separate requirements file preserves PyPI-compatible package metadata.

```python
import numpy as np
import embodied_human as eh

human = eh.build_human(eh.HumanConfig().replace("vision", "eyemodel"), seed=7)
vision = human.vision

mtf = vision.optical_mtf([2.0, 8.0, 24.0], eccentricity_deg=0.0)
print(mtf.mtf)       # radially averaged optical MTF at 2, 8 and 24 cycles/deg
print(mtf.ee50_um)   # 50% encircled-energy spot radius on the retina, um

stimulus = np.zeros((32, 32, 3), dtype=np.float64)
stimulus[:, 16:] = 0.9
retinal = vision.retinal_response(stimulus, distance_mm=1000.0)
print(retinal.cone_excitations.shape)        # R*/cone/s across the patch
print(sorted(retinal.rgc_rates))             # midget/parasol/bistratified pathways
```

`optical_mtf` takes non-negative spatial frequencies in **cycles/degree** and an eccentricity in **degrees**. `retinal_response` takes an `(H, W)` or `(H, W, 3)` sRGB stimulus array (`uint8` in `[0, 255]` or floating point in `[0, 1]`) placed on a fronto-parallel plane at `distance_mm` (**millimetres**) along the optical axis and subtending `fov_deg` horizontally. Smits (1999) RGB-to-spectrum upsampling and `display_luminance_cd_m2` (`cd/m²`) convert uncalibrated sRGB values into spectral radiance; real display metamerism requires measured subpixel spectra via upstream's native scene API.

Trials are independent and deterministic. Mosaic placement and ray sampling are fixed by `cone_seed`, evaluation runs on CPU without stochastic photon or membrane noise, NumPy error modes modified by upstream dependencies are restored, and Python/NumPy global random streams are untouched. Defaults and their provenance are in `EyeModelParameters` and `vision.params.provenance()`.

`perceive` still executes the inherited Geisler and Perry (1998) multiresolution contrast-threshold baseline (`FoveatedVision`). Optical MTFs and RGC rates are explicit biophysical outputs; there is no fitted RGC-to-object or RGC-to-lane decoder, and no claim that selecting `vision="eyemodel"` changes SuRT, DRT or driving takeover benchmarks.
