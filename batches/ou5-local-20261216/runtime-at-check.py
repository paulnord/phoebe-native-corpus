"""PHOEBE model calculations shared by the browser worker and native checks.

The browser calls these functions inside Pyodide. No HTTP/model server is used.
"""
import hashlib
import importlib.metadata
import importlib.util
import json
from pathlib import Path
import math
import platform
import sys
import time
from functools import lru_cache
import numpy as np
import phoebe


DEFAULTS = {
    "inclination": 84.5, "radius_primary": 0.21, "radius_secondary": 0.17,
    "temperature_ratio": 0.84, "mass_ratio": 0.75, "eccentricity": 0.0,
    "omega": 90.0, "period": 1.8, "epoch": 0.0,
    "distortion": False, "irradiation": False, "contact": False, "semidetached": False,
    "donor": "primary",
    "fillout_factor": 0.25, "primary_mass": 1.2, "primary_teff": 6300.0,
}
LIMITS = {
    "inclination": (0.0, 90.0), "radius_primary": (0.015, 0.32),
    "radius_secondary": (0.015, 0.29), "temperature_ratio": (0.40, 1.40),
    "mass_ratio": (0.14, 1.5), "eccentricity": (0.0, 0.50),
    "omega": (0.0, 360.0), "period": (0.1, 100.0), "epoch": (-1e9, 1e9),
    "fillout_factor": (0.05, 0.67),
    "primary_mass": (0.4, 12.0), "primary_teff": (3500.0, 25000.0),
}
HOT_LIMITS = {"primary_teff": (40000., 140000.), "primary_mass": (.10, 12.), "radius_primary": (.015, .45), "radius_secondary": (.015, .33),
              "temperature_ratio": (.02, 1.40), "mass_ratio": (.03, 1.50)}
SEMI_LIMITS = dict(LIMITS, radius_primary=(.015, .50), radius_secondary=(.015, .50))
# A numerical tolerance for comparison at the critical surface, in units of a.
ROCHE_TOL = 1e-9
# The original paired blackbody examples have their own stellar physics.
MATCHED_BANDS = {"th315": "OGLE-IV:I", "phr1040": "GaiaDR3:G"}
SURVEY_SHA256 = {
    "OGLE-IV:I": "c73ec3ded39ce295beabe7eca5d2013d58236c4ef3c131e5707189219d2c5448",
    "GaiaDR3:G": "f3dec62a7072670cbaef4d6c8db93bff771f60c93c207844453e9c1c8618a950",
    "Kepler:mean": "c9a4226f11527f3a85f3444fb0935de82a03545f31d7f747dff200cf6ec59dfd"
}
ORIGINAL_BANDS = ("Johnson:V", "Johnson:U", "Johnson:B", "SDSS:g", "SDSS:r", "Cousins:I",
                 "GaiaDR3:BP", "GaiaDR3:RP", "TESS:T", "Johnson:J", *SURVEY_SHA256)
WFC_BANDS = ("INTWFC:g", "INTWFC:r", "INTWFC:i")
# Verify downloaded tables independently of any browser preview.
OPTICAL_SHA256 = {
    "Cousins:R": "1212814bbce2dfa1d558c113dcef8bb4a722f23035da156e4b8e43fbc18c04b5",
    "SDSS:u": "9e32f996e0cd41a87c012440d9bd225cc7b98c9ead199ff23a1ac3253c2d5774",
    "SDSS:i": "362b1a0f0740afcd9171e5c25c4a43ca279ea676d00a14c79d37b240fbcd2f09",
    "SDSS:z": "c544cc4265d5d6d79ed85fd3b7100e6ab9e63c118776455d2495523719caabfe"
}
EXTRA_SHA256 = {
    "2MASS:J": "8ac6426c133e384bcdd83c14fd86365a0d338f73cf39bc0dac019f31574f4d46",
    "2MASS:H": "0eb67e7bf2645fd1046afadb8240ffaa323acc4c5e02199be790c182349e4fbc",
    "2MASS:Ks": "10812ca42629369c8a8febf0bebe6179b695cac0db66d366946d01c99d696dcc",
    "INTWFC:i": "5ac94bd042647bdbe38cbf6ba21542de3b9224d8ce46422955795d3bd82e8540"
}
MODEL_BANDS = ORIGINAL_BANDS + tuple(OPTICAL_SHA256) + tuple(EXTRA_SHA256)
SUPPORTED_BANDS = MODEL_BANDS + tuple(b for b in WFC_BANDS if b not in MODEL_BANDS)


@lru_cache(maxsize=1)
def _ou5():
    path = Path(__file__).with_name("ou5_native.py")
    spec = importlib.util.spec_from_file_location("phoebe_lab_ou5", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module



# All non-V filters require the full native corpus table profile.
MULTIBAND_CONTENT = ("blackbody:Inorm", "ck2004:Imu", "ck2004:Inorm", "ck2004:ld", "ck2004:ldint",
                     "tmap_sdO:Imu", "tmap_sdO:Inorm", "tmap_sdO:ld", "tmap_sdO:ldint")
_ordinary_band = "Johnson:V"
_hot_bundles = {}
_bundle = None
_contact_bundle = None
_semi_bundles = {}
_orbit_mesh_bundles = {}
_last_complete = None
_last_invalid_diagnostic = None
# The detached branch below is intentionally unchanged.  Keep the verified
# detached reference fingerprint while contact physics lives in its own branch.
DETACHED_REFERENCE_PHYSICS_SHA256 = "fc433ee05a2a630d3d38ca2379c4aa196bb231eb7b496df8e400ec6d9b7b8fd0"


@lru_cache(maxsize=1)
def runtime_diagnostic():
    """Return enough local provenance to compare a failing hosted runtime."""
    versions = {}
    for name in ("numpy", "scipy", "astropy", "matplotlib"):
        try:
            versions[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            versions[name] = "unavailable"
    diagnostic = {
        "python": sys.version.split()[0],
        "phoebe": phoebe.__version__,
        **versions,
        "passband": "Johnson:V",
        "platform": platform.platform(),
        "machine": platform.machine(),
        "libc": " ".join(value for value in platform.libc_ver() if value) or "unavailable",
    }
    try:
        filename = Path(phoebe.list_installed_passbands(full_dict=True)["Johnson:V"]["fname"])
        diagnostic.update(
            passband_bytes=filename.stat().st_size,
            passband_sha256=hashlib.sha256(filename.read_bytes()).hexdigest(),
        )
    except (KeyError, OSError, TypeError):
        diagnostic.update(passband_bytes=None, passband_sha256="unavailable")
    for module_name in ("libphoebe", "phoebe.algorithms.ceclipse"):
        key = module_name.rsplit(".", 1)[-1] + "_sha256"
        try:
            origin = Path(importlib.util.find_spec(module_name).origin)
            diagnostic[key] = hashlib.sha256(origin.read_bytes()).hexdigest()
        except (AttributeError, ImportError, OSError, TypeError):
            diagnostic[key] = "unavailable"
    return diagnostic


def _compute_option_diagnostic(bundle):
    def value(qualifier, **kwargs):
        try:
            answer = bundle.get_value(qualifier, **kwargs)
            return answer.tolist() if hasattr(answer, "tolist") else answer
        except Exception as error:
            return f"unavailable:{type(error).__name__}"
    return {
        "atm_primary": value("atm", component="primary", context="compute"),
        "atm_secondary": value("atm", component="secondary", context="compute"),
        "ld_primary": value("ld_mode", component="primary", dataset="observed_lc", context="dataset"),
        "ld_secondary": value("ld_mode", component="secondary", dataset="observed_lc", context="dataset"),
        "irrad_method": value("irrad_method", context="compute"),
        "eclipse_method": value("eclipse_method", context="compute"),
        "mesh_primary": value("mesh_method", component="primary", context="compute"),
        "mesh_secondary": value("mesh_method", component="secondary", context="compute"),
        "distortion_primary": value("distortion_method", component="primary", context="compute"),
        "distortion_secondary": value("distortion_method", component="secondary", context="compute"),
        "triangles_primary": value("ntriangles", component="primary", context="compute"),
        "triangles_secondary": value("ntriangles", component="secondary", context="compute"),
    }


def _flux_diagnostic(phases, flux):
    expected = np.asarray(phases, dtype=float)
    actual = np.asarray(flux, dtype=float)
    bad = np.flatnonzero(~np.isfinite(actual) | (actual <= 0)) if actual.ndim == 1 else np.array([], dtype=int)
    bad_phases = expected[bad[:8]].tolist() if actual.shape == expected.shape else []
    finite = actual[np.isfinite(actual)]
    return {
        "samples": f"{actual.size}/{expected.size}", "invalid": int(len(bad)),
        "invalid_phases": bad_phases,
        "finite_min": float(np.min(finite)) if finite.size else None,
        "finite_max": float(np.max(finite)) if finite.size else None,
    }


def _diagnostic_blackbody_probe(bundle, phases):
    """Test atmosphere interpolation after failure without changing the result bundle."""
    try:
        probe = bundle.copy()
        probe.set_value_all("atm", value="blackbody")
        probe.set_value_all("ld_mode", dataset="observed_lc", value="manual")
        probe.set_value_all("ld_func", dataset="observed_lc", value="linear")
        probe.set_value_all("ld_coeffs", dataset="observed_lc", value=[0.0])
        probe.run_compute(model="diagnostic_blackbody", overwrite=True, progressbar=False)
        flux = np.asarray(probe.get_value(
            "fluxes", dataset="observed_lc", model="diagnostic_blackbody"), dtype=float)
        return {"settings": "blackbody/manual-linear", **_flux_diagnostic(phases, flux)}
    except Exception as error:
        return {"settings": "blackbody/manual-linear", "error": f"{type(error).__name__}: {str(error)[:300]}"}


def _invalid_curve_diagnostic(phases, flux, *, bundle=None, parameters_used=None, quality=None):
    curve = _flux_diagnostic(phases, flux)
    runtime = runtime_diagnostic()
    options = _compute_option_diagnostic(bundle) if bundle is not None else None
    probe = _diagnostic_blackbody_probe(bundle, phases) if bundle is not None else None
    payload = None if parameters_used is None else {
        key: parameters_used.get(key, DEFAULTS[key]) for key in (
            "contact", "semidetached", "donor", "inclination", "radius_primary",
            "radius_secondary", "fillout_factor", "temperature_ratio", "mass_ratio",
            "eccentricity", "omega", "period", "distortion", "irradiation", "primary_mass", "primary_teff")
    }
    finite_range = (f"{curve['finite_min']}..{curve['finite_max']}"
                    if curve["finite_min"] is not None else "none..none")
    return (
        f"samples={curve['samples']}; invalid={curve['invalid']}; "
        f"invalid phases={curve['invalid_phases']}; finite range={finite_range}; "
        f"Python {runtime['python']}; PHOEBE {runtime['phoebe']}; NumPy {runtime['numpy']}; "
        f"SciPy {runtime['scipy']}; Astropy {runtime['astropy']}; Matplotlib {runtime['matplotlib']}; "
        f"model passband={(parameters_used or {}).get('model_passband', 'Johnson:V')}; "
        f"startup Johnson:V {runtime['passband_sha256']} ({runtime['passband_bytes']} bytes); "
        f"platform={runtime['platform']}; machine={runtime['machine']}; libc={runtime['libc']}; "
        f"libphoebe={runtime['libphoebe_sha256']}; ceclipse={runtime['ceclipse_sha256']}; "
        f"quality={quality}; payload={json.dumps(payload, sort_keys=True)}; "
        f"compute_options={json.dumps(options, sort_keys=True)}; "
        f"diagnostic_probe={json.dumps(probe, sort_keys=True)}"
    )


def last_invalid_curve_diagnostic():
    """Return the last full invalid native-curve diagnostic in this process."""
    return _last_invalid_diagnostic or "No invalid native curve has been recorded in this kernel."


def _stage(message):
    try:
        from js import modelProgress
        modelProgress(json.dumps({"stage": message}))
    except ImportError:
        pass


@lru_cache(maxsize=256)
def free_lobe_radius(q, donor):
    """Circular synchronous volume-equivalent Roche radius in units of separation."""
    import libphoebe
    companion_to_free_mass = q if donor == "secondary" else 1. / q
    volume = libphoebe.roche_misaligned_critical_volume(companion_to_free_mass, 1., 1., 0.)
    return (3. * volume / (4. * math.pi)) ** (1. / 3.)


def parameters(values):
    result = dict(DEFAULTS)
    if "model_passband" in values:
        band = values["model_passband"]
        if band not in SUPPORTED_BANDS:
            raise ValueError("Choose an available PHOEBE Lab model passband.")
        result["model_passband"] = band
    if "companion_atmosphere" in values:
        companion = values["companion_atmosphere"]
        if companion not in ("ck2004", "blackbody"):
            raise ValueError("Choose a supported companion atmosphere.")
        result["companion_atmosphere"] = companion
    atm = values.get("hot_atmosphere", "standard")
    if atm not in ("standard", "blackbody", "tmap_sdO"):
        raise ValueError("Choose a supported native hot-primary atmosphere.")
    hot = atm != "standard"
    bounds = dict(LIMITS, **HOT_LIMITS) if hot else SEMI_LIMITS if values.get("semidetached") else LIMITS
    for key, limits in bounds.items():
        value = float(values.get(key, result[key]))
        if not math.isfinite(value) or not limits[0] <= value <= limits[1]:
            raise ValueError(f"{key.replace('_', ' ')} must be between {limits[0]} and {limits[1]}.")
        result[key] = value
    for key in ("distortion", "irradiation", "contact", "semidetached"):
        value = values.get(key, result[key])
        if not isinstance(value, bool):
            raise ValueError(f"{key} must be true or false.")
        result[key] = value
    donor = values.get("donor", result["donor"])
    if donor not in ("primary", "secondary"):
        raise ValueError("Donor must be primary or secondary.")
    result["donor"] = donor
    if result["contact"] and result["semidetached"]:
        raise ValueError("Choose detached, semi-detached, or contact geometry.")
    if (result["contact"] or result["semidetached"]) and result["eccentricity"] != 0:
        raise ValueError("Contact and semi-detached modes currently support circular orbits only.")
    if result["semidetached"]:
        free = "primary" if donor == "secondary" else "secondary"
        lobe = free_lobe_radius(result["mass_ratio"], donor)
        if result["radius_" + free] > lobe - ROCHE_TOL:
            raise ValueError(f"The free {free} must stay inside its Roche lobe (R/a = {lobe:.4f} at this mass ratio).")
    if hot:
        if result["contact"] or result["semidetached"]:
            raise ValueError("Hot-primary mode currently requires detached geometry.")
        efficiency = float(values.get("hot_efficiency", 1.0))
        helium = float(values.get("hot_loghefrac", -.97))
        if not 0 <= efficiency <= 1 or not -1.55 <= helium <= -.42:
            raise ValueError("Check irradiation efficiency and the TMAP sdO helium-grid bounds.")
        result.update(hot_atmosphere=atm, hot_efficiency=efficiency, hot_loghefrac=helium)
    return result


def observations(dataset, p, *, sort=True):
    x = np.asarray(dataset.get("x", []), dtype=float)
    y = np.asarray(dataset.get("y", []), dtype=float)
    if x.ndim != 1 or y.ndim != 1 or len(x) != len(y) or not 8 <= len(x) <= 5000:
        raise ValueError("Load between 8 and 5,000 observations with matching horizontal and brightness values.")
    if not (np.isfinite(x).all() and np.isfinite(y).all()):
        raise ValueError("Observations contain missing or non-numeric values.")
    sigma = dataset.get("sigma")
    sigma = None if sigma is None else np.asarray(sigma, dtype=float)
    if sigma is not None and (sigma.shape != y.shape or not np.isfinite(sigma).all() or np.any(sigma <= 0)):
        raise ValueError("Each uncertainty must be finite and greater than zero.")
    if dataset.get("y_kind", "flux") not in {"flux", "magnitude"} or dataset.get("x_kind", "phase") not in {"phase", "time"}:
        raise ValueError("Choose phase or time coordinates, and flux or magnitude brightness.")
    if dataset.get("y_kind", "flux") == "magnitude":
        flux = 10.0 ** (-0.4 * (y - np.median(y)))
        if sigma is not None:
            sigma = (0.4 * np.log(10.0)) * flux * sigma
    else:
        flux = y.copy()
    if not np.isfinite(flux).all() or np.any(flux <= 0):
        raise ValueError("Flux values must be positive. Select Magnitude if the file contains magnitudes.")
    scale = float(np.median(flux))
    flux = flux / scale
    if sigma is not None:
        sigma = sigma / scale
    if dataset.get("x_kind", "phase") == "time":
        phase = (x - p["epoch"]) / p["period"]
    else:
        phase = x.copy()
    phase = (phase + 0.5) % 1.0 - 0.5
    if not sort:
        return phase, flux, sigma
    order = np.argsort(phase)
    return phase[order], flux[order], None if sigma is None else sigma[order]


def _reset_curve_bundle(p):
    """Discard one cached PHOEBE curve bundle without touching other geometries."""
    global _bundle, _contact_bundle, _semi_bundles
    if p["contact"]:
        _contact_bundle = None
    elif p["semidetached"]:
        _semi_bundles.pop(p["donor"], None)
    else:
        _bundle = None


def _physical_flux(p, quality, *, phases=None, ntriangles=None, _retry_invalid=True):
    global _bundle, _contact_bundle, _semi_bundles, _last_invalid_diagnostic, _ordinary_band
    _last_invalid_diagnostic = None
    if p.get("hot_atmosphere") in ("blackbody", "tmap_sdO"):
        return _hot_primary_flux(p, quality, phases=phases, ntriangles=ntriangles)
    band = p.get("model_passband", "Johnson:V")
    if band != "Johnson:V":
        if band not in MODEL_BANDS:
            raise ValueError("Ordinary binaries require a supported multiband filter.")
        _ensure_matched_band(band)
    if band != _ordinary_band:
        # Each bundle owns its passband and atmosphere tables. Rebuild on a
        # filter change and keep the number of warm PHOEBE bundles bounded.
        _bundle = _contact_bundle = None
        _semi_bundles.clear()
        _ordinary_band = band
    if p["contact"] and _contact_bundle is None:
        _stage("Building the native contact-envelope system…")
        _contact_bundle = phoebe.default_contact_binary()
        _contact_bundle.flip_constraint("mass@primary", solve_for="sma@binary")
        _contact_bundle.set_value("mass", component="primary", value=1.2)
        _contact_bundle.flip_constraint("pot@contact_envelope", solve_for="requiv@primary")
        _contact_bundle.flip_constraint("fillout_factor@contact_envelope", solve_for="pot@contact_envelope")
        _contact_bundle.add_dataset("lc", compute_phases=np.linspace(-0.5, 0.5, 81),
                                    dataset="observed_lc", passband=band)
    if p["semidetached"] and p["donor"] not in _semi_bundles:
        donor = p["donor"]
        _stage(f"Building the native semi-detached system ({donor} donor)…")
        semi = phoebe.default_binary(semidetached=donor)
        semi.flip_constraint("mass@primary", solve_for="sma@binary")
        semi.set_value("mass", component="primary", value=1.2)
        semi.add_dataset("lc", compute_phases=np.linspace(-0.5, 0.5, 81),
                         dataset="observed_lc", passband=band)
        _semi_bundles[donor] = semi
    if not p["contact"] and not p["semidetached"] and _bundle is None:
        _stage("Building the binary-star system…")
        _bundle = phoebe.default_binary()
        _bundle.flip_constraint("mass@primary", solve_for="sma@binary")
        _bundle.set_value("mass", component="primary", value=1.2)
        _bundle.add_dataset("lc", compute_phases=np.linspace(-0.5, 0.5, 81),
                            dataset="observed_lc", passband=band)
    _stage("Applying the model parameters…")
    b = _contact_bundle if p["contact"] else _semi_bundles[p["donor"]] if p["semidetached"] else _bundle
    if band == "INTWFC:i":
        b.set_value("intens_weighting@observed_lc", value="photon")
    b.set_value("mass", component="primary", value=p.get("primary_mass", 1.2))
    b.set_value("period", component="binary", value=p["period"])
    b.set_value("q", component="binary", value=p["mass_ratio"])
    if p["contact"]:
        b.set_value("fillout_factor", component="contact_envelope", context="component",
                    value=p["fillout_factor"])
    elif p["semidetached"]:
        separation = b.get_value("sma", component="binary", context="component")
        free = "secondary" if p["donor"] == "primary" else "primary"
        b.set_value("requiv", component=free, context="component", value=p[f"radius_{free}"] * separation)
    else:
        separation = b.get_value("sma", component="binary", context="component")
        b.set_value("requiv", component="primary", value=p["radius_primary"] * separation)
        b.set_value("requiv", component="secondary", value=p["radius_secondary"] * separation)
    b.set_value("teff", component="primary", value=p.get("primary_teff", 6300.0))
    b.set_value("teff", component="secondary", value=p.get("primary_teff", 6300.0) * p["temperature_ratio"])
    b.set_value("incl", component="binary", value=p["inclination"])
    if not p["contact"] and not p["semidetached"]:
        b.set_value("ecc", component="binary", value=p["eccentricity"])
        b.set_value("per0", component="binary", value=p["omega"])
    b.set_value("irrad_method", value="horvat" if p["irradiation"] else "none")
    if not p["contact"] and not p["semidetached"]:
        b.set_value_all("distortion_method", value="roche" if p["distortion"] else "sphere")
    refined = quality == "refined"
    if phases is None:
        phases = np.linspace(-0.5, 0.5, 201 if refined else 81)
    b.set_value("compute_phases", dataset="observed_lc", context="dataset", value=phases)
    default_triangles = 1500 if refined else (800 if p["contact"] or p["semidetached"] else 400)
    b.set_value_all("ntriangles", value=ntriangles if ntriangles is not None else default_triangles)
    try:
        _stage("Calculating the stellar surfaces and light curve…")
        b.run_compute(model="ui_model", overwrite=True, progressbar=False)
    except Exception as error:
        message = str(error)
        if "atmosphere extrapolation" in message.lower():
            raise ValueError("This geometry may be physical, but the selected atmosphere table does not cover "
                             "one star's temperature or surface gravity. " + message[:350]) from error
        if "overflow" in message.lower() or "roche" in message.lower():
            raise ValueError("This geometry reaches a Roche-lobe limit. Reduce a radius or eccentricity, or adjust the mass ratio.") from error
        raise ValueError(message[:650]) from error
    flux = np.asarray(b.get_value("fluxes", dataset="observed_lc", model="ui_model"), dtype=float)
    _stage("Comparing the model with observations…")
    invalid = flux.shape != np.asarray(phases).shape or not np.isfinite(flux).all() or np.any(flux <= 0)
    if invalid and _retry_invalid:
        # PHOEBE bundles are deliberately reused for interactive speed. If its
        # cached model state ever returns invalid samples, retry the identical
        # physical request once with a fresh bundle before blaming geometry.
        _stage("Rebuilding the cached PHOEBE model after an invalid light curve…")
        _reset_curve_bundle(p)
        return _physical_flux(p, quality, phases=phases, ntriangles=ntriangles, _retry_invalid=False)
    if invalid:
        mode = "contact" if p["contact"] else (f"semi-detached {p['donor']}-donor" if p["semidetached"] else "detached")
        detail = _invalid_curve_diagnostic(
            phases, flux, bundle=b, parameters_used=p, quality=quality)
        _last_invalid_diagnostic = detail
        raise ValueError(
            f"PHOEBE could not produce a finite, positive {mode} light curve after rebuilding the cached model. "
            f"Reset the parameters to a supported configuration and retry. Runtime diagnostic: {detail}"
        )
    return phases, flux


@lru_cache(maxsize=4)
def _extra_file(band):
    table = Path(__file__).resolve().parent / "extended" / (band.lower().replace(":", "_") + ".fits")
    if hashlib.sha256(table.read_bytes()).hexdigest() != EXTRA_SHA256[band]:
        raise ValueError(f"Checksum failed for the bundled {band} table.")
    return table


def _ensure_matched_band(band, ou5=False):
    if sys.platform != "emscripten" and band in WFC_BANDS and ou5:
        # The archived exposure comparison has its own restricted table with this same label.
        from phoebe.atmospheres import passbands
        archive = _ou5()
        checksum = archive.MANIFEST[band]["table_sha256"]
        table = archive.ASSETS / f"int_wfc_{band[-1]}.fits"
        info = phoebe.list_installed_passbands(full_dict=True).get(band)
        if not info or Path(info["fname"]) != table:
            passbands._init_passband(str(archive.checked(table, checksum)), check_for_update=False)
        if Path(phoebe.list_installed_passbands(full_dict=True)[band]["fname"]) != table:
            raise ValueError(f"Could not select the archived Ou 5 {band} table.")
        return checksum
    if band in EXTRA_SHA256 and sys.platform != "emscripten":
        from phoebe.atmospheres import passbands
        # Refreshing PHOEBE's online tables can discard process-local registrations.
        table = _extra_file(band)
        info = phoebe.list_installed_passbands(full_dict=True).get(band)
        if not info or Path(info["fname"]) != table:
            passbands._init_passband(str(table), check_for_update=False)
            info = phoebe.list_installed_passbands(full_dict=True).get(band)
        if not info or Path(info["fname"]) != table or not set(MULTIBAND_CONTENT).issubset(info["content"]):
            raise ValueError(f"The bundled {band} response or atmosphere data are unavailable.")
        return EXTRA_SHA256[band]
    return _ensure_catalog_band(band)


@lru_cache(maxsize=len(SUPPORTED_BANDS))
def _ensure_catalog_band(band):
    if band not in SUPPORTED_BANDS or band == "Johnson:V" or sys.platform == "emscripten":
        raise ValueError("This matched passband is available only in native Colab.")
    if band in WFC_BANDS:
        raise ValueError("The restricted WFC tables require an Ou 5 observation set.")
    import ast
    import tempfile
    import urllib.request
    from astropy.io import fits
    installed = phoebe.list_installed_passbands(full_dict=True)
    required = MULTIBAND_CONTENT
    expected = SURVEY_SHA256.get(band) or OPTICAL_SHA256.get(band)
    def fingerprint(info):
        return hashlib.sha256(Path(info["fname"]).read_bytes()).hexdigest()
    cached = installed.get(band, {})
    if (not set(required).issubset(cached.get("content", ())) or
            (expected and fingerprint(cached) != expected)):
        _stage(f"Loading the {band} passband from PHOEBE…")
        url = f"https://tables.phoebe-project.org/pbs/{band}/{','.join(required)}?phoebe_version=2.5.4&gzipped=false"
        try:
            with urllib.request.urlopen(url, timeout=90) as response:
                data = response.read(16 * 1024 * 1024 + 1)
            if len(data) > 16 * 1024 * 1024:
                raise ValueError("Unexpected passband file size.")
            if expected and hashlib.sha256(data).hexdigest() != expected:
                raise ValueError(f"The {band} table differs from the verified PHOEBE table.")
            with tempfile.TemporaryDirectory(prefix="phoebe-lab-passband-") as tmp:
                file = Path(tmp) / (band.lower().replace(":", "_") + ".fits")
                file.write_bytes(data)
                h = fits.getheader(file)
                if f'{h["PBSET"]}:{h["PBNAME"]}' != band or not set(required).issubset(ast.literal_eval(h["CONTENT"])):
                    raise ValueError("The response is missing the requested passband or atmosphere tables.")
                phoebe.install_passband(str(file))
            # PHOEBE 2.5.4 can initially register the install source pathname.
            # Refresh from its persistent passband directories once staging is gone.
            installed = phoebe.list_installed_passbands(refresh=True, full_dict=True)
        except Exception as error:
            raise ValueError(f"Native {band} unavailable. PHOEBE could not load or verify this table. {error}") from error
    info = installed[band]
    if not set(required).issubset(info["content"]):
        raise ValueError(f"The installed {band} table lacks the requested atmosphere data.")
    checksum = fingerprint(info)
    if expected and checksum != expected:
        raise ValueError(f"The installed {band} table differs from the verified PHOEBE table.")
    return checksum


def _hot_primary_flux(p, quality, *, phases=None, ntriangles=None):
    # Separate bundle, so the usual CK2004 model and its cached state are untouched.
    atm = p["hot_atmosphere"]
    band = p.get("_matched_passband", "Johnson:V")
    pair_gravity = p.get("_paired_blackbody_gravity")
    key = (atm, band, pair_gravity, p.get("_ou5", False))
    if band != "Johnson:V":
        _ensure_matched_band(band, p.get("_ou5", False))
    if key not in _hot_bundles:
        b = phoebe.default_binary()
        b.flip_constraint("mass@primary", solve_for="sma@binary")
        b.add_dataset("lc", compute_phases=[0.], dataset="observed_lc", passband=band)
        b.set_value("atm", component="primary", context="compute", value=atm)
        b.set_value("atm", component="secondary", context="compute", value="ck2004")
        b.set_value("gravb_bol", component="primary", value=1.)
        b.set_value("irrad_frac_refl_bol", component="primary", value=1.)
        if atm == "blackbody":
            b.set_value("ld_mode", component="primary", dataset="observed_lc", value="manual")
            b.set_value("ld_func", component="primary", dataset="observed_lc", value="linear")
            b.set_value("ld_coeffs", component="primary", dataset="observed_lc", value=[.03])
        if pair_gravity is not None:
            # This is a stellar preset, not a property of the passband.
            # Only the passband and its trial limb darkening change on switching.
            ld = .25 if band == "OGLE-IV:I" else .30
            b.set_value_all("atm", context="compute", value="blackbody")
            b.set_value_all("ld_mode", dataset="observed_lc", value="manual")
            b.set_value_all("ld_func", dataset="observed_lc", value="linear")
            b.set_value_all("ld_coeffs", dataset="observed_lc", value=[ld])
            b.set_value_all("ld_mode_bol", value="manual")
            b.set_value_all("ld_func_bol", value="linear")
            b.set_value_all("ld_coeffs_bol", value=[.30])
            b.set_value("gravb_bol", component="secondary", value=pair_gravity)
        if p.get("_ou5"):
            _ou5().configure(b)
        if band == "INTWFC:i":
            b.set_value("intens_weighting@observed_lc", value="photon")
        elif band.startswith("2MASS:"):
            # The IPAC relative spectral response already includes the photon factor.
            b.set_value("intens_weighting@observed_lc", value="energy")
        _hot_bundles[key] = b
    b = _hot_bundles[key]
    b.set_value("period", component="binary", value=p["period"])
    b.set_value("mass", component="primary", value=p["primary_mass"])
    b.set_value("q", component="binary", value=p["mass_ratio"])
    b.set_value("incl", component="binary", value=p["inclination"])
    b.set_value("ecc", component="binary", value=p["eccentricity"])
    b.set_value("per0", component="binary", value=p["omega"])
    sma = b.get_value("sma", component="binary", context="component")
    for component, factor in (("primary", 1.), ("secondary", p["temperature_ratio"])):
        b.set_value("teff", component=component, value=p["primary_teff"]*factor)
        b.set_value("requiv", component=component, value=p[f"radius_{component}"]*sma)
    if atm == "tmap_sdO":
        b.set_value("loghefrac", component="primary", value=p["hot_loghefrac"])
    b.set_value("irrad_frac_refl_bol", component="secondary", value=p["hot_efficiency"])
    b.set_value("irrad_method", context="compute", value="horvat" if p["irradiation"] else "none")
    b.set_value_all("distortion_method", value="roche" if p["distortion"] else "sphere")
    phases = np.array(phases if phases is not None else np.linspace(-.5,.5,129))
    b.set_value("compute_phases", dataset="observed_lc", context="dataset", value=phases)
    b.set_value_all("ntriangles", value=ntriangles or (1500 if quality=="refined" else 600))
    _stage("Calculating the hot primary with native PHOEBE…")
    try:
        b.run_compute(model="ui_model", overwrite=True, progressbar=False)
    except Exception as err:
        raise ValueError(f"Native {atm} calculation failed. Check the atmosphere temperature, surface gravity and composition, or Roche geometry. {err}") from err
    flux = np.asarray(b.get_value("fluxes", dataset="observed_lc", model="ui_model"))
    if flux.shape != phases.shape or not np.isfinite(flux).all() or np.any(flux <= 0):
        raise ValueError(f"Native {atm} calculation returned invalid fluxes; no preview substituted.")
    return phases, flux


def _raw_model(p, quality, *, phases=None, ntriangles=None):
    grid, flux = _physical_flux(p, quality, phases=phases, ntriangles=ntriangles)
    return grid, flux / np.median(flux)


def _orbit_surface_bundle(p):
    """Return a phase-zero native mesh bundle for constrained geometries."""
    geometry = "contact" if p["contact"] else f"semi_{p['donor']}"
    if geometry in _orbit_mesh_bundles:
        return _orbit_mesh_bundles[geometry]
    if p["contact"]:
        b = phoebe.default_contact_binary()
        b.flip_constraint("mass@primary", solve_for="sma@binary")
        b.set_value("mass", component="primary", value=1.2)
        b.flip_constraint("pot@contact_envelope", solve_for="requiv@primary")
        b.flip_constraint("fillout_factor@contact_envelope", solve_for="pot@contact_envelope")
    else:
        b = phoebe.default_binary(semidetached=p["donor"])
        b.flip_constraint("mass@primary", solve_for="sma@binary")
        b.set_value("mass", component="primary", value=1.2)
    b.add_dataset("mesh", dataset="orbit_mesh", compute_phases=[0.0],
                  columns=["xs", "ys", "zs"])
    _orbit_mesh_bundles[geometry] = b
    return b


@lru_cache(maxsize=8)
def _cached_orbit_surface(shape_values, requested_triangles):
    p = dict(DEFAULTS, **dict(shape_values))
    b = _orbit_surface_bundle(p)
    if band == "INTWFC:i":
        b.set_value("intens_weighting@observed_lc", value="photon")
    b.set_value("mass", component="primary", value=p.get("primary_mass", 1.2))
    b.set_value("period", component="binary", value=p["period"])
    b.set_value("q", component="binary", value=p["mass_ratio"])
    if p["contact"]:
        b.set_value("fillout_factor", component="contact_envelope", context="component",
                    value=p["fillout_factor"])
    else:
        free = "secondary" if p["donor"] == "primary" else "primary"
        separation = b.get_value("sma", component="binary", context="component")
        b.set_value("requiv", component=free, context="component",
                    value=p[f"radius_{free}"] * separation)
    # The surface shape does not depend on temperature or viewing inclination,
    # but PHOEBE still requires finite stellar values for the mesh backend.
    b.set_value("teff", component="primary", value=p.get("primary_teff", 6300.0))
    b.set_value("teff", component="secondary", value=p.get("primary_teff", 6300.0) * p["temperature_ratio"])
    b.set_value("incl", component="binary", value=p["inclination"])
    actual = int(requested_triangles)
    while True:
        b.set_value_all("ntriangles", value=actual)
        try:
            b.run_compute(model="orbit_surface", overwrite=True, progressbar=False)
            break
        except TypeError as error:
            # Coarse contact meshes can split incompletely at the neck. A single
            # bounded retry retains the native common surface without inventing
            # detached substitutes.
            if not p["contact"] or actual >= 1000 or "Mesh failed or incomplete" not in str(error):
                raise
            actual = 1000
    components = []
    for star in b.hierarchy.get_stars():
        triangles = np.asarray(b.get_value("xyz_elements", component=star,
                                           dataset="orbit_mesh", model="orbit_surface"), dtype=float)
        if triangles.ndim != 3 or triangles.shape[1:] != (3, 3) or not np.isfinite(triangles).all():
            raise ValueError("PHOEBE returned an incomplete orbit surface mesh.")
        components.append({"name": star, "triangles": np.round(triangles, 9).tolist()})
    sma = float(b.get_value("sma", component="binary", context="component"))
    radius_over_sma = {
        star: float(b.get_value("requiv", component=star, context="component")) / sma
        for star in b.hierarchy.get_stars()
    }
    result = {"schema": 1, "source": f"native PHOEBE {phoebe.__version__}",
              "geometry": "contact" if p["contact"] else "semi", "donor": p["donor"],
              "frame": "primary_origin" if p["contact"] else "component_local",
              "phase": 0.0, "triangles_requested": int(requested_triangles),
              "triangles_actual": actual, "components": components,
              "radius_over_sma": radius_over_sma}
    if p["contact"]:
        import libphoebe
        q = float(p["mass_ratio"])
        pot = float(b.get_value("pot", component="contact_envelope", context="component"))
        result["neck"] = float(libphoebe.roche_contact_neck_min(np.pi/2, q, 1.0, pot)["xmin"])
    return result


def surface_mesh(payload):
    """Build/cache a native phase-zero mesh for orbit animation.

    The returned coordinates are in separation units in PHOEBE's co-rotating
    frame. Semi-detached component meshes are local to each star; contact mesh
    halves share the primary-origin common-envelope frame and meet at ``neck``.
    """
    p = parameters(payload.get("parameters", {}))
    if not (p["contact"] or p["semidetached"]):
        raise ValueError("Native constrained surfaces are available for semi-detached or contact geometry.")
    requested = payload.get("triangles", 500)
    if type(requested) is not int or requested not in (300, 500, 800, 1500):
        raise ValueError("Choose 300, 500, 800 or 1500 surface triangles.")
    keys = ["contact", "semidetached", "donor", "mass_ratio", "period",
            "inclination", "temperature_ratio", "fillout_factor",
            "radius_primary", "radius_secondary", "primary_mass", "primary_teff"]
    values = tuple((key, p[key]) for key in keys)
    return _cached_orbit_surface(values, requested)


def _cadence_average(phases, flux, at, dataset, p):
    """Centered boxcar over the periodic piecewise-linear native curve, including the seam.

    Integrate on the actual (possibly uneven) progressive grid. Keep cached native
    samples instantaneous so changes of period/cadence never double-smooth them.
    """
    seconds = dataset.get("integration_seconds", 0.)
    if not isinstance(seconds, (int, float)) or not math.isfinite(seconds) or seconds < 0:
        raise ValueError("A finite nonnegative integration time in seconds is required.")
    if seconds == 0:
        return flux if at is phases else np.interp(at, phases, flux)
    duration = seconds / (86400. * p["period"])
    step = np.diff(phases)
    if np.any(step <= 0) or not np.isclose(phases[-1]-phases[0], 1.):
        raise ValueError("Cadence averaging requires a complete native orbit.")
    area = np.r_[0., np.cumsum(step*(flux[1:]+flux[:-1])*.5)]
    slope = np.diff(flux) / step

    def primitive(x):
        cycles, offset = np.divmod(x - phases[0], 1.)
        phase = phases[0] + offset
        j = np.clip(np.searchsorted(phases, phase, side="right")-1, 0, len(step)-1)
        dx = phase-phases[j]
        return cycles*area[-1] + area[j] + dx*(flux[j] + .5*dx*slope[j])

    return (primitive(at + .5*duration) - primitive(at - .5*duration))/duration


def _comparison(phases, flux, dataset, p, fitted_count=0, *, sort=True):
    x, y, sigma = observations(dataset, p, sort=sort)
    predicted = _cadence_average(phases, flux, x, dataset, p)
    weights = np.ones_like(y) if sigma is None else 1.0 / sigma ** 2
    normalization = float(np.sum(weights * y * predicted) / np.sum(weights * predicted ** 2))
    predicted *= normalization
    residual = y - predicted
    dof = len(y) - fitted_count - 1  # Includes the fitted multiplicative normalization.
    chi2 = None if sigma is None or dof <= 0 else float(np.sum((residual / sigma) ** 2) / dof)
    return {
        "phase": x.tolist(), "flux": y.tolist(),
        "sigma": None if sigma is None else sigma.tolist(),
        "model_at_data": predicted.tolist(), "residual": residual.tolist(),
        "rms": float(np.sqrt(np.mean(residual ** 2))), "reduced_chi2": chi2,
        "normalization": normalization,
    }


@lru_cache(maxsize=8)
def _cached_geometry(values, quality):
    return _raw_model(dict(values), quality)


def _geometry(p, quality):
    # Changing observations or folding epoch needs only a new comparison.
    # Every distinct physical model is still calculated by PHOEBE.
    return _cached_geometry(tuple(sorted((k, v) for k, v in p.items() if k != "epoch")), quality)


def _check_native_passband(dataset, p):
    if dataset.get("model_disabled") or dataset.get("native_preview_blocked"):
        raise ValueError("This atlas entry has observations only. A matched native passband or detached geometry is required.")
    inferred = dataset.get("live_blackbody_passband")
    if inferred is not None and (inferred != MATCHED_BANDS.get(dataset.get("atlas_id")) or
                                  inferred != dataset.get("native_passband")):
        raise ValueError("This light curve does not have that matched native passband.")
    observed = dataset.get("observed_passband")
    if observed and observed not in SUPPORTED_BANDS and "model_passband" not in p:
        raise ValueError("Choose a model passband explicitly for these observations.")
    selected = p.get("model_passband", inferred or observed or "Johnson:V")
    restricted = set(WFC_BANDS) - set(MODEL_BANDS)
    if selected in restricted or observed in restricted or (observed in WFC_BANDS and dataset.get("atlas_id") == "ou5"):
        if sys.platform == "emscripten" or observed not in WFC_BANDS:
            raise ValueError("Choose the corresponding native Ou 5 example for this WFC band.")
        _ou5().validate(dataset, p)
        p["_ou5"] = True
    companion = p.get("companion_atmosphere", "blackbody" if inferred else "ck2004")
    if companion == "blackbody" and not inferred:
        raise ValueError("Two blackbodies require the Th 3-15 or PHR J1040−5417 stellar preset.")
    if inferred:
        if p.get("hot_atmosphere") != "blackbody" or p["contact"] or p["semidetached"]:
            raise ValueError("These stellar presets require a detached blackbody primary.")
        if companion == "blackbody":
            p["_paired_blackbody_gravity"] = 1. if inferred == "OGLE-IV:I" else .32
    if selected != "Johnson:V":
        if selected not in SUPPORTED_BANDS or sys.platform == "emscripten":
            raise ValueError("Choose an available native PHOEBE Lab model passband.")
        p["model_passband"] = selected
        p["_matched_passband"] = selected
    elif ("model_passband" not in p and
          p.get("hot_atmosphere") in ("blackbody", "tmap_sdO") and
          (dataset.get("atlas_id") == "hen2155" or dataset.get("native_passband") != "Johnson:V")):
        raise ValueError("Select Johnson V explicitly for a hot-star comparison in that band.")


def compute(payload):
    started = time.perf_counter()
    p = parameters(payload.get("parameters", {}))
    _check_native_passband(payload["dataset"], p)
    quality = "refined" if payload.get("quality") == "refined" else "preview"
    if p.get("_ou5"):
        return _ou5_result(p, quality, payload["dataset"], started, 129)
    phases, flux = _geometry(p, quality)
    return _curve_result(p, quality, phases, flux, payload["dataset"], started)


def _curve_result(p, quality, phases, flux, dataset, started, fitted_count=0):
    comparison = _comparison(phases, flux, dataset, p, fitted_count)
    return _curve_metadata(p, quality, phases, dataset, started, comparison,
                           _cadence_average(phases, flux, phases, dataset, p) * comparison["normalization"])


def _ou5_result(p, quality, dataset, started, count):
    # A first-time filter download refreshes PHOEBE's passband registry.
    # Finish it before selecting the Ou 5 bolometric table for this calculation.
    if "_matched_passband" in p:
        _ensure_matched_band(p["_matched_passband"], p.get("_ou5", False))
    phases, curve, comparison, extra = _ou5().calculate(
        p, dataset, quality, count, observations, _hot_primary_flux)
    return {**_curve_metadata(p, quality, phases, dataset, started, comparison, curve), **extra}


def _curve_metadata(p, quality, phases, dataset, started, comparison, curve):
    return {
        "parameters": {k: v for k, v in p.items() if not k.startswith("_")},
        **({"secondary_atmosphere": "blackbody", "secondary_gravb_bol": p["_paired_blackbody_gravity"]}
           if "_paired_blackbody_gravity" in p else {"secondary_atmosphere": "ck2004"} if p.get("hot_atmosphere") else {}),
        "passband": p.get("_matched_passband", "Johnson:V"),
        **({"passband_sha256": _ensure_matched_band(p["_matched_passband"], p.get("_ou5", False))} if "_matched_passband" in p else {}),
        "quality": quality, "phases": phases.tolist(),
        "model": curve.tolist(),
        **({"integration_seconds": dataset["integration_seconds"], "integration_method": "periodic_linear_boxcar"}
           if dataset.get("integration_seconds") else {}),
        "comparison": comparison, "seconds": time.perf_counter() - started,
        "engine": f"PHOEBE {phoebe.__version__}",
    }


def _phase_batches(surface=False):
    """Indices on the final grid. Each batch is spread across the orbit."""
    first_step = 128 if surface else 8
    batch_size = 8 if surface else 64
    yield 512 // first_step + 1, tuple(range(0, 513, first_step))
    step = first_step
    while step > 1:
        step //= 2
        new = range(step, 512, 2 * step)
        # Interleave new samples around the orbit so each update covers both eclipses.
        chunks = max(1, len(new) // batch_size)
        for offset in range(chunks):
            yield 512 // step + 1, tuple(new[offset::chunks])


@lru_cache(maxsize=64)
def _phase_flux(values, quality, indices):
    phases = np.asarray(indices, dtype=float) / 512 - .5
    _, flux = _physical_flux(dict(values), quality, phases=phases)
    return flux


@lru_cache(maxsize=1)
def _surface_references():
    path = Path(__file__).with_name("surface-references.json")
    if not path.is_file():
        return []
    data = json.loads(path.read_text())
    physics = DETACHED_REFERENCE_PHYSICS_SHA256
    if (data["version"] != phoebe.__version__ or data.get("physics_sha256") != physics
            or data["triangles"] != 400 or data["passband"] != "Johnson:V"
            or not np.array_equal(data["phases"], np.linspace(-.5, .5, 513))):
        return []
    passband = phoebe.list_installed_passbands(full_dict=True)["Johnson:V"]["fname"]
    if hashlib.sha256(Path(passband).read_bytes()).hexdigest() != data["passband_sha256"]:
        return []
    return data["references"]


def progressive_curve(payload, fitted_count=0, initial_flux=None):
    """Yield successive exact display curves, then a complete scientific result."""
    global _last_complete
    started = time.perf_counter()
    p = parameters(payload.get("parameters", {}))
    _check_native_passband(payload["dataset"], p)
    quality = "refined" if payload.get("quality") == "refined" else "preview"
    values = tuple(sorted((k, v) for k, v in p.items() if k != "epoch"))
    surface = p["contact"] or p["semidetached"] or p["distortion"] or p["irradiation"]
    plot_count = payload.get("plot_phases", 513)
    if type(plot_count) is not int or plot_count not in (129, 513):
        raise ValueError("Choose 129 or 513 plot phases.")
    if p.get("_ou5"):
        yield {"type": "result", "result": _ou5_result(p, quality, payload["dataset"], started, plot_count)}
        return
    if p.get("hot_atmosphere"):
        phases, flux = _raw_model(p, quality, phases=np.linspace(-.5,.5,plot_count))
        result = _curve_result(p, quality, phases, flux, payload["dataset"], started, fitted_count)
        result["hot_atmosphere"] = p["hot_atmosphere"]
        yield {"type": "result", "result": result}
        return
    stride = 512 // (plot_count - 1)
    if (surface and not p["contact"] and not p["semidetached"] and quality == "preview"
            and not fitted_count and p["primary_mass"] == 1.2 and p["primary_teff"] == 6300
            and p.get("model_passband", "Johnson:V") == "Johnson:V"):
        for saved in _surface_references():
            if all(p.get(key) == value for key, value in saved["parameters"].items()):
                flux = np.asarray(saved["flux"])[::stride]
                result = _curve_result(p, quality, np.linspace(-.5, .5, plot_count), flux / np.median(flux),
                                       payload["dataset"], started, fitted_count)
                result["source"] = "stored_exact"
                yield {"type": "result", "result": result}
                return
    geometry_key = (quality, values)
    if _last_complete is not None and _last_complete[0] == geometry_key:
        phases, flux = _last_complete[1:]
        if len(phases) >= plot_count:
            step = (len(phases) - 1) // (plot_count - 1)
            samples = flux[::step]
            result = _curve_result(p, quality, phases[::step], samples / np.median(samples),
                                   payload["dataset"], started, fitted_count)
            result["source"] = "reused_geometry"
            yield {"type": "result", "result": result}
            return
        if initial_flux is None or len(initial_flux) < len(flux):
            initial_flux = flux  # Reuse the completed coarse grid in absolute flux units.
    physical = np.full(513, np.nan)
    pending = [batch for batch in _phase_batches(surface) if batch[0] <= plot_count]
    if initial_flux is not None:
        count = len(initial_flux)
        indices = tuple(range(0, 513, 512 // (count - 1)))
        pending = [(count, indices)] + [batch for batch in pending if batch[0] > count]
    width = max(1, min(8, int(payload.get("workers", 1)))) if surface else 1
    first = True
    while pending:
        wave = pending[:1 if first else width]
        del pending[:len(wave)]
        first = False
        if initial_flux is not None:
            fluxes = [initial_flux]
            initial_flux = None
        elif len(wave) > 1:
            groups = [indices for _, indices in wave]
            fluxes = yield {"type": "work", "groups": groups, "parameters": p, "quality": quality}
            if len(fluxes) != len(groups):
                raise ValueError("Incomplete PHOEBE worker response.")
        else:
            fluxes = [_phase_flux(values, quality, wave[0][1])]
        for (target, indices), samples in zip(wave, fluxes):
            samples = np.asarray(samples)
            if samples.shape != (len(indices),) or not np.all(np.isfinite(samples) & (samples > 0)):
                raise ValueError("Invalid PHOEBE worker flux.")
            physical[list(indices)] = samples
            present = np.flatnonzero(np.isfinite(physical))
            phases = present / 512 - .5
            flux = physical[present]
            normalized = flux / np.median(flux)
            result = _curve_result(p, quality, phases, normalized, payload["dataset"], started, fitted_count)
            if len(present) == plot_count:
                _last_complete = (geometry_key, phases, flux)
                yield {"type": "result", "result": result}
            else:
                yield {"type": "partial", "phases": result["phases"], "model": result["model"], "target": target,
                       "passband": result["passband"], "integration_seconds": result.get("integration_seconds", 0)}


def worker_flux(payload):
    values = tuple(sorted((k, v) for k, v in parameters(payload["parameters"]).items() if k != "epoch"))
    return _phase_flux(values, payload["quality"], tuple(payload["indices"])).tolist()


def _fit_parameters(payload):
    from scipy.optimize import brentq, least_squares
    initial = parameters(payload.get("parameters", {}))
    keys = payload.get("fit", [])
    count = payload.get("fit_phases", 129)
    if type(count) is not int or count not in (65, 129, 513):
        raise ValueError("Choose 65, 129 or 513 fit phases.")
    phases = np.linspace(-.5, .5, count)
    steps = {"inclination": .025, "radius_primary": .0002, "radius_secondary": .0002,
             "temperature_ratio": .0005, "mass_ratio": .002, "eccentricity": .0002,
             "omega": .1, "period": initial["period"] * .0002, "fillout_factor": .0005}
    if not keys or len(set(keys)) != len(keys) or not set(keys) <= steps.keys():
        raise ValueError("Select one or more distinct slider parameters.")
    if "omega" in keys and initial["eccentricity"] == 0 and "eccentricity" not in keys:
        raise ValueError("To fit periastron angle at zero eccentricity, also select eccentricity.")
    if initial["contact"]:
        allowed = {"inclination", "fillout_factor", "temperature_ratio", "mass_ratio", "period"}
        if not set(keys) <= allowed:
            raise ValueError("Contact fits use inclination, fill-out, temperature ratio, mass ratio or period.")
    if initial["semidetached"]:
        free_radius = "radius_secondary" if initial["donor"] == "primary" else "radius_primary"
        allowed = {"inclination", free_radius, "temperature_ratio", "mass_ratio", "period"}
        if not set(keys) <= allowed:
            raise ValueError("Semi-detached fits use inclination, the free-star radius, temperature ratio, mass ratio or period.")
    dataset = payload["dataset"]
    _, _, sigma = observations(dataset, initial, sort=False)
    if "period" in keys and dataset.get("x_kind") == "time":
        baseline = max(initial["period"], np.max(np.abs(np.asarray(dataset["x"]) - initial["epoch"])))
        # Limit the phase drift of a derivative probe to a tenth of a grid interval.
        steps["period"] = min(steps["period"], initial["period"]**2 / (10 * (count - 1) * baseline))
    quality = "refined" if payload.get("quality") == "refined" else "preview"
    bounds = SEMI_LIMITS if initial["semidetached"] else LIMITS
    lower = np.array([bounds[key][0] for key in keys])
    upper = np.array([bounds[key][1] for key in keys])
    start = np.array([initial[key] for key in keys])
    scaled_radius = initial["semidetached"] and free_radius in keys and "mass_ratio" in keys
    if initial["semidetached"]:
        def radius_ceiling(q):
            return min(bounds[free_radius][1], free_lobe_radius(q, initial["donor"]) - ROCHE_TOL)

        if scaled_radius:
            # Search in fractional coordinates so simultaneous q and R trials stay physical.
            i = keys.index(free_radius)
            radius_min = lower[i]
            span = radius_ceiling(initial["mass_ratio"]) - radius_min
            start[i] = (initial[free_radius] - radius_min) / span
            lower[i], upper[i] = 0., 1.
            steps[free_radius] /= span
        elif free_radius in keys:
            upper[keys.index(free_radius)] = radius_ceiling(initial["mass_ratio"])
        elif "mass_ratio" in keys:
            # With a fixed radius the lobe can cut off one end of the mass-ratio interval.
            i = keys.index("mass_ratio")
            def clearance(q):
                return free_lobe_radius(q, initial["donor"]) - ROCHE_TOL - initial[free_radius]
            if clearance(lower[i]) < 0:
                lower[i] = brentq(clearance, lower[i], initial["mass_ratio"])
            if clearance(upper[i]) < 0:
                upper[i] = brentq(clearance, initial["mass_ratio"], upper[i])
            if upper[i] <= lower[i]:
                raise ValueError("The fixed stellar radius leaves no range to fit the mass ratio.")
    if "omega" in keys:
        # Search continuously through the 0/360 seam, then report the slider angle.
        i = keys.index("omega")
        lower[i], upper[i] = initial["omega"] - 180., initial["omega"] + 180.
    best = {"cost": float("inf")}
    evaluations = 0

    @lru_cache(maxsize=20)
    def evaluate(values):
        nonlocal evaluations
        evaluations += 1
        p = dict(initial, **dict(zip(keys, values)))
        if scaled_radius:
            p[free_radius] = (initial[free_radius] if np.array_equal(values, start) else
                              radius_min + p[free_radius] * (radius_ceiling(p["mass_ratio"]) - radius_min))
        if "omega" in keys:
            p["omega"] %= 360.
        geometry_key = (quality, tuple(sorted((k,v) for k,v in p.items() if k != "epoch")))
        if (_last_complete is not None and _last_complete[0] == geometry_key
                and len(_last_complete[1]) >= count):
            flux = _last_complete[2][::(len(_last_complete[1]) - 1) // (count - 1)]
            seed = None  # The complete display grid is already available.
        else:
            _, flux = _physical_flux(p, quality, phases=phases)
            seed = flux  # Keep absolute flux for merging with later midpoint batches.
        # Each optimizer row must follow the same exposure as trial periods reorder phases.
        comparison = _comparison(phases, flux / np.median(flux), dataset, p, len(keys), sort=False)
        residual = np.asarray(comparison["residual"])
        if sigma is not None:
            residual = residual / sigma
        cost = float(np.dot(residual, residual))
        if cost < best["cost"]:
            best.update(cost=cost, parameters=p, seed=seed)
        try:
            from js import modelProgress
            modelProgress(json.dumps({"evaluation": evaluations, "rms": comparison["rms"]}))
        except ImportError:
            pass
        return residual

    def residual(x):
        return evaluate(tuple(map(float, x)))

    def jacobian(x):
        base = residual(x)
        columns = []
        for i, key in enumerate(keys):
            probe = x.copy()
            step = max(steps[key], 4 * np.spacing(max(1., abs(x[i]))))
            forward, backward = min(step, upper[i] - x[i]), min(step, x[i] - lower[i])
            probe[i] += forward if forward >= backward else -backward
            columns.append((residual(probe) - base) / (probe[i] - x[i]))
        return np.column_stack(columns)

    residual(start)  # Include the exact starting model, even when a bound is active.
    inclination_only = list(keys) == ["inclination"]
    if inclination_only:
        from scipy.optimize import minimize_scalar

        # A tiny finite-difference gradient can be misleading at 90 degrees
        # or near a change in eclipse topology. Scan the allowed interval
        # first, then refine its best sampled neighborhood without derivatives.
        anchors = sorted({float(lower[0]), 30., 50., 65., 75., 82.5, 87.,
                          float(upper[0]), float(start[0])})

        failed_trials = set()

        def objective(inclination):
            inclination = float(inclination)
            if inclination not in failed_trials:
                try:
                    r = evaluate((inclination,))
                    return float(np.dot(r, r))
                except ValueError:
                    # The starting model was already checked above. Some
                    # optional angles can hit a native numerical failure;
                    # do not let one bad trial discard the valid fits.
                    failed_trials.add(inclination)
            return 1e100

        k = min(range(len(anchors)), key=lambda j: objective(anchors[j]))
        bracket = (anchors[max(0, k-1)], anchors[min(len(anchors)-1, k+1)])
        result = minimize_scalar(objective, bounds=bracket, method="bounded",
                                 options={"xatol": .05, "maxiter": 12})
    else:
        result = least_squares(
            residual, start, bounds=(lower, upper), jac=jacobian,
            x_scale="jac", max_nfev=12, ftol=2e-4, xtol=1e-8, gtol=2e-4,
        )
    info = {"parameters": keys, "evaluations": evaluations, "objective_phases": len(phases),
            "objective_triangles": 1500 if quality == "refined" else (800 if initial["contact"] or initial["semidetached"] else 400),
            "converged": bool(result.success), "message": str(result.message)}
    if inclination_only:
        info["search"] = "inclination-scan-and-refine"
        info["invalid_trials"] = len(failed_trials)
        if len(failed_trials) >= evaluations-1:
            info.update(converged=False, message="No alternative inclination returned a valid native light curve.")
    return best["parameters"], info, best["seed"]


def progressive_fit(payload):
    dataset = payload.get("dataset", {})
    p = parameters(payload.get("parameters", {}))
    _check_native_passband(dataset, p)
    observed = dataset.get("observed_passband")
    if not observed and dataset.get("synthetic"):
        observed = dataset.get("native_passband") or "Johnson:V"
    if observed and observed != p.get("model_passband", "Johnson:V"):
        raise ValueError("Automatic fitting requires the observed passband.")
    if p.get("hot_atmosphere", "standard") != "standard":
        raise ValueError("Hot-primary mode supports manual forward modelling, not automatic fitting.")
    started = time.perf_counter()
    # Preserve a passband inferred from an import in every trial and in its seed grid.
    best, info, seed = _fit_parameters(dict(payload, parameters=p))
    yield {"type": "fit_parameters", "parameters": best}
    curve = progressive_curve(dict(payload, parameters=best, plot_phases=513), fitted_count=len(info["parameters"]), initial_flux=seed)
    response = None
    while True:
        update = curve.send(response)
        if update["type"] == "result":
            update["result"]["fit"] = info
            update["result"]["seconds"] = time.perf_counter() - started
            yield update
            return
        response = yield update


def fit(payload):
    if payload.get("parameters", {}).get("hot_atmosphere", "standard") != "standard":
        raise ValueError("Hot-primary mode supports manual forward modelling, not automatic fitting.")
    for update in progressive_fit(dict(payload, workers=1)):
        if update["type"] == "result":
            return update["result"]


def dispatch_json(text):
    payload = json.loads(text)
    result = fit(payload) if payload.get("operation") == "fit" else compute(payload)
    return json.dumps(result, allow_nan=False)
