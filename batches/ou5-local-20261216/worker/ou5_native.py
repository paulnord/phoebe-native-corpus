"""Instrument-specific Ou 5 data, native WFC grids and exposure-integrated comparison."""

import hashlib
import json
from functools import lru_cache
from pathlib import Path

import numpy as np
import phoebe
from phoebe.atmospheres import passbands

ASSETS = Path(__file__).resolve().parent / "ou5"
MANIFEST = json.loads((ASSETS / "manifest.json").read_text())


def checked(path, digest):
    if hashlib.sha256(path.read_bytes()).hexdigest() != digest:
        raise ValueError(f"Ou 5 checksum failed for {path.name}. Reload the development notebook.")
    return path


@lru_cache(maxsize=3)
def reference(band):
    record = MANIFEST[band]
    tag = band[-1]
    table = checked(ASSETS / f"int_wfc_{tag}.fits", record["table_sha256"])
    # Register only in this PHOEBE 2.5.4 process. Avoid modifying global or user tables.
    phoebe.list_installed_passbands()
    passbands._init_passband(str(table), check_for_update=False)
    if Path(phoebe.list_installed_passbands(full_dict=True)[band]["fname"]) != table:
        raise ValueError(f"Could not register the local {band} response.")
    example = ASSETS.parents[1] / "examples" / f"ou5-int-wfc-{tag}.json"
    obs = json.loads(checked(example, record["example_sha256"]).read_text())
    with np.load(
        checked(ASSETS / f"{tag}.npz", record["reference_sha256"]), allow_pickle=False
    ) as data:
        return obs, data["phase"], data["flux"], data["integrated"]


def validate(dataset, params):
    band = dataset.get("observed_passband")
    if band not in MANIFEST or dataset.get("atlas_id") != "ou5":
        raise ValueError("Select an instrument-specific Ou 5 example to use an INT/WFC table.")
    if (
        params.get("hot_atmosphere") != "tmap_sdO"
        or params.get("companion_atmosphere", "ck2004") != "ck2004"
    ):
        raise ValueError("The Ou 5 examples require a TMAP sdO primary and a CK2004 companion.")
    obs = reference(band)[0]
    for key in (
        "native_passband",
        "x_kind",
        "y_kind",
        "time_system",
        "x",
        "y",
        "sigma",
        "row_source",
        "source_indices",
        "ing_runs",
        "exposure_seconds",
    ):
        if dataset.get(key) != obs[key]:
            raise ValueError(
                "Ou 5 observations or exposure metadata changed. Reload the WFC example."
            )


def configure(bundle):
    bundle.set_value("pblum_mode@observed_lc", value="absolute")
    bundle.set_value("intens_weighting@observed_lc", value="photon")
    bundle.set_value("gravb_bol@secondary", value=0.32)
    bundle.set_value("distance", value=3100.0 * phoebe.u.pc)
    bundle.set_value("vgamma", value=-26.2 * phoebe.u.km / phoebe.u.s)
    for key in ("atm_extrapolation_method", "ld_extrapolation_method", "blending_method"):
        bundle.set_value_all(key, value="none", check_visible=False)
    for star, grid in (("primary", "tmap_sdO"), ("secondary", "ck2004")):
        bundle.set_value("ld_mode", component=star, dataset="observed_lc", value="interp")
        bundle.set_value("ld_mode_bol", component=star, value="lookup")
        bundle.set_value("ld_coeffs_source_bol", component=star, value=grid, check_visible=False)


def native_flux(hot_flux, p, quality, phases, ntriangles):
    """Use the exact bolometric grid of the archived binary for live edits.

    The launcher serializes kernel calculations. Restore the notebook's current
    grid, including its loaded object, even if the WFC computation fails.
    """
    band = "Bolometric:900-40000"
    expected = MANIFEST["INTWFC:g"]["bolometric_sha256"]
    bundled = Path(passbands.__file__).parent / "tables/passbands/bolometric.fits"
    previous = passbands._pbtable[band]
    try:
        passbands._init_passband(str(checked(bundled, expected)), check_for_update=False)
        return hot_flux(p, quality, phases=phases, ntriangles=ntriangles)
    finally:
        passbands._pbtable[band] = previous


def calculate(p, dataset, quality, count, observations, hot_flux):
    band = dataset["observed_passband"]
    record = MANIFEST[band]
    obs, grid, flux, integrated = reference(band)
    phase, y, sigma = observations(dataset, p, sort=False)
    durations = np.asarray(obs["exposure_seconds"])
    # Only the untouched published binary can reuse the archived 6,000-triangle fluxes.
    preset = all(p.get(k) == v for k, v in record["params"].items()) and p["omega"] == 90.0
    if preset:
        source = "ou5_reference"
        points = 15
        mesh = record["ntriangles"]
    else:
        # Evaluate native flux at the actual exposure nodes as well as the display grid.
        source = "ou5_live"
        points, mesh = (15, 1500) if quality == "refined" else (5, 600)
        nodes, weights = np.polynomial.legendre.leggauss(points)
        windows = phase[:, None] + durations[:, None] * nodes / (2.0 * 86400 * p["period"])
        windows = np.where(
            windows < -0.5, windows + 1, np.where(windows > 0.5, windows - 1, windows)
        )
        grid = np.linspace(-0.5, 0.5, count)
        full = np.unique(np.r_[grid, windows.ravel()])
        _, native = native_flux(hot_flux, p, quality, full, mesh)
        integrated = native[np.searchsorted(full, windows)] @ (weights / 2.0)
        flux = native[np.searchsorted(full, grid)]
    # Normalize to Lab's observed flux scale using a single weighted magnitude
    # offset in the two out-of-eclipse intervals of the original comparison.
    anchor = (abs(phase) > 0.07) & (abs(phase) < 0.43)
    if anchor.sum() < 2:
        raise ValueError(
            "Too few points outside eclipse to set the magnitude offset. Check period and epoch."
        )
    weights = np.asarray(obs["sigma"]) ** -2
    norm = 10.0 ** np.average(np.log10(y[anchor] / integrated[anchor]), weights=weights[anchor])
    predicted = integrated * norm
    residual = y - predicted
    oc = -2.5 * np.log10(y / predicted)
    idx = np.argsort(phase)
    comp = {
        k: np.asarray(v)[idx].tolist()
        for k, v in dict(
            phase=phase,
            flux=y,
            sigma=sigma,
            model_at_data=predicted,
            residual=residual,
            oc_mag=oc,
            exposure_seconds=durations,
            source_indices=obs["source_indices"],
        ).items()
    }
    comp.update(
        normalization=float(norm),
        rms=float(np.sqrt(np.mean(residual**2))),
        reduced_chi2=float(np.sum(weights * oc**2) / (len(y) - 1)),
        weighted_rms_mag=float(np.sqrt(np.average(oc**2, weights=weights))),
        offset_points=int(anchor.sum()),
    )
    return (
        grid,
        flux * norm,
        comp,
        dict(
            source=source,
            mesh_target=mesh,
            bolometric_sha256=record["bolometric_sha256"],
            integration_nodes=points,
            integration_method="per_exposure_gauss_legendre",
            hot_atmosphere=p["hot_atmosphere"],
        ),
    )
