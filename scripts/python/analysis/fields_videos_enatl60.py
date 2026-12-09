"""Videos of Power Spectral Density error."""

# ruff: noqa: B023

import sys
from typing import Any

import numpy as np
import torch
from matplotlib import pyplot as plt
from matplotlib.animation import FuncAnimation
from matplotlib.artist import Artist

from qgsw import plots
from qgsw.cli import parse_output_folder, parse_run_id
from qgsw.configs.core import Configuration
from qgsw.decomposition.base import SpaceDecomposition
from qgsw.decomposition.coefficients import DecompositionCoefs
from qgsw.decomposition.core import (
    build_basis_from_params_dict,
    build_space_basis_from_params_dict,
)
from qgsw.decomposition.supports.time.base import TimeSupportFunction
from qgsw.eNATL60 import seasons
from qgsw.eNATL60.fields_computations import (
    compute_streamfunction_with_atmospheric_pressure_xy_avg,
)
from qgsw.eNATL60.interpolation import (
    build_regridder,
    compute_lonlat_from_regular_xy_grid,
    lonlat_to_xy,
)
from qgsw.eNATL60.loading import (
    load_datasets,
    retrieve_dates,
    sort_files_by_dates,
)
from qgsw.eNATL60.var_keys import (
    ATMOS_PRESSURE,
    LATITUDE,
    LONGITUDE,
    MERIDIONAL_WIND_10M,
    SSH,
    STREAMFUNCTION,
    TIME,
    ZONAL_WIND_10M,
)
from qgsw.logging.core import getLogger, setup_root_logger
from qgsw.logging.utils import box, sec2text, step
from qgsw.models.qg.psiq.modified.forced import (
    QGPSIQForced,
    QGPSIQForcedSurfML,
    QGPSIQRGPsi2TransportDR,
)
from qgsw.models.sv.core import SurfaceVorticity
from qgsw.physics.constants import EARTH_ANGULAR_ROTATION, EARTH_RADIUS
from qgsw.physics.coriolis.beta_plane import BetaPlane
from qgsw.plots.plt_wrapper import retrieve_imshow_data
from qgsw.scripts.boundaries import extract_wide_psi_bc
from qgsw.scripts.eNATL60 import (
    da_to_tensor,
    filter_streamfunction,
    format_ds,
    load_netcdfs,
)
from qgsw.scripts.output import (
    OutputFolder,
    retrieve_output_folder,
)
from qgsw.scripts.pv import build_pv_funcs
from qgsw.scripts.setups.boundaries import (
    BCBasisNames,
    retrieve_bc,
)
from qgsw.scripts.setups.model import setup_model
from qgsw.spatial.core.discretization import SpaceDiscretization2D
from qgsw.spatial.core.grid import Grid2D
from qgsw.specs import defaults
from qgsw.utils.reshaping import crop
from qgsw.utils.storage import get_path_from_env

torch.backends.cudnn.deterministic = True
torch.set_grad_enabled(False)

logger = getLogger(__name__)

specs = defaults.get()

# Must match the training script.
data_dt = 7200
data_n_steps = 240
n_file_per_cycle = 20


b = 4


def setup(
    cycle: int,
    output: OutputFolder,
    model_type: str,
    space: SpaceDiscretization2D,
) -> tuple[
    dict[str, TimeSupportFunction],
    SpaceDecomposition,
    dict[str, TimeSupportFunction],
]:
    """Setup model.

    Args:
        cycle (int): Cycle.
        output (OutputFolder): Output.
        model_type (str): Model type.
        space (SpaceDiscretization2D): Space to localize BC onto.

    Returns:
        torch.Tensor | None: Wind conversion coefficient if available.
    """
    nb_cycles = len(output.optim.load())
    if cycle >= nb_cycles:
        return {}, None, {}
    bases_params = output.basis.load()[cycle]
    results = output.results.load()[cycle]
    if model_type == QGPSIQForced.get_type():
        basis_external = build_basis_from_params_dict(bases_params["external"])
        coefs = DecompositionCoefs.from_dict(results["external"])
        basis_external.set_coefs(coefs)

        fields = {"external": basis_external.localize(*space.q.xy)}
    elif model_type == QGPSIQRGPsi2TransportDR.get_type():
        basis_dynamical = build_basis_from_params_dict(
            bases_params["dynamical"]
        )
        coefs = DecompositionCoefs.from_dict(results["dynamical"])
        basis_dynamical.set_coefs(coefs)

        fields = {"dynamical": basis_dynamical.localize(*space.psi.xy)}
    elif model_type == QGPSIQForcedSurfML.get_type():
        basis_dynamical = build_basis_from_params_dict(
            bases_params["dynamical"]
        )
        coefs = DecompositionCoefs.from_dict(results["dynamical"])
        basis_dynamical.set_coefs(coefs)
        basis_external = build_basis_from_params_dict(bases_params["external"])
        coefs = DecompositionCoefs.from_dict(results["external"])
        basis_external.set_coefs(coefs)

        fields = {
            "dynamical": basis_dynamical.localize(*space.psi.xy),
            "external": basis_external.localize(*space.psi.xy),
        }
    elif model_type == SurfaceVorticity.get_type():
        basis_psi_a = build_basis_from_params_dict(bases_params["psi"])
        coefs = DecompositionCoefs.from_dict(results["psi"])
        basis_psi_a.set_coefs(coefs)
        basis_chi_a = build_basis_from_params_dict(bases_params["chi"])
        coefs = DecompositionCoefs.from_dict(results["chi"])
        basis_chi_a.set_coefs(coefs)

        fields = {
            "psi_a": basis_psi_a.localize(*space.q.xy),
            "chi_a": basis_chi_a.localize(*space.widen(1, 1).q.xy),
        }

    if model_type == "RG0":
        return {}, None, {}

    bcs_bases = {
        BCBasisNames.TOP.value: build_basis_from_params_dict(
            bases_params[BCBasisNames.TOP.value]
        ),
        BCBasisNames.BOTTOM.value: build_basis_from_params_dict(
            bases_params[BCBasisNames.BOTTOM.value]
        ),
        BCBasisNames.LEFT.value: build_basis_from_params_dict(
            bases_params[BCBasisNames.LEFT.value]
        ),
        BCBasisNames.RIGHT.value: build_basis_from_params_dict(
            bases_params[BCBasisNames.RIGHT.value]
        ),
    }

    for k, basis in bcs_bases.items():
        basis.set_coefs(DecompositionCoefs.from_dict(results[k]))

    ic_basis = build_space_basis_from_params_dict(bases_params["ic"])
    ic_basis.set_coefs(DecompositionCoefs.from_dict(results["ic"]))

    return fields, ic_basis, bcs_bases


if __name__ == "__main__":
    output_folder = parse_output_folder()
    run_id = parse_run_id()

    try:
        output = retrieve_output_folder(
            output_folder,
            run_id,
        )
    except FileNotFoundError:
        msg = "ERROR: Not output file available."
        logger.critical(msg)
        sys.exit(1)

    params = output.params.load()
    setup_root_logger(params["verbose"])

    config = Configuration.from_toml(output.config)
    n_cycles: int = params["cycles"]
    with_wind = not params["no_wind"]

    # Simulation parameters
    dt = params["dt"]
    if data_dt % dt != 0:
        msg = f"Timestep must divide data timestep, hence {data_dt}."
        raise ValueError(msg)
    dt_ratios = data_dt // dt
    # Same conversion as training (used as an offset in number of files).
    separation = int(params["separation"] * dt / 3600 / 24)

    ## Load eNATL60 grid

    data_folder = get_path_from_env(key="eNATL60_FOLDER")
    files = list((data_folder / "MEANDERS" / "gridT").glob("*.nc"))
    files = sort_files_by_dates(*files)

    season = {
        "summer": seasons.SUMMER,
        "autumn": seasons.AUTUMN,
        "winter": seasons.WINTER,
        "spring": seasons.SPRING,
    }

    in_season = retrieve_dates(*files.tolist()).month.isin(
        season[params["season"]]
    )
    if ((in_season[1:]) & (~in_season[:-1])).sum() + int(in_season[0]) > 1:
        msg = "Non-time-contiguous data for this season in provided dataset."
        raise ValueError(msg)
    files = files[in_season]

    ds = load_datasets(files[0], format_func=format_ds)

    lons, lats = compute_lonlat_from_regular_xy_grid(
        ds[LONGITUDE],
        ds[LATITUDE],
        dx=params["dx"],
        dy=params["dy"],
    )
    xs, ys, lons0, lat0 = lonlat_to_xy(lons, lats)

    beta_plane = BetaPlane(
        f0=2 * EARTH_ANGULAR_ROTATION * np.sin(lat0),
        beta=2 * EARTH_ANGULAR_ROTATION * np.cos(lat0) / EARTH_RADIUS,
    )
    f0 = beta_plane.f0

    psi_regridder = build_regridder(ds, lons, lats)

    ## Areas

    space_2d = SpaceDiscretization2D.from_psi_grid(
        Grid2D(
            x=torch.tensor(xs.round(), **specs),
            y=torch.tensor(ys.round(), **specs),
        )
    )

    space_interior = space_2d.slice(
        b,
        space_2d.psi.xy.x.shape[0] - b,
        b,
        space_2d.psi.xy.x.shape[1] - b,
    )

    dx = space_interior.dx
    dy = space_interior.dy

    # Parameters

    H = config.model.h
    g_prime = config.model.g_prime

    # Model
    model = setup_model(
        params["model_type"],
        space_interior,
        H,
        g_prime,
        beta_plane,
        dt,
        config.physics.slip_coef,
    )

    # PV computation
    y_w = space_2d.q.xy.y[0, :].unsqueeze(0)
    beta_effect_wide = beta_plane.beta * (y_w - model.y0)
    build_q_rg = build_pv_funcs(
        dx,
        dy,
        beta_plane.f0,
        beta_effect_wide
        * (params["model_type"] != SurfaceVorticity.get_type()),
        b,
        space_2d.nx,
    )

    for c in range(n_cycles):
        start_cycle = c * n_file_per_cycle + c * separation
        end_cycle = (c + 1) * n_file_per_cycle + c * separation

        msg = f"Making videos for cycle {step(c + 1, n_cycles)}"
        logger.info(box(msg))
        torch.cuda.reset_peak_memory_stats()

        files_for_cycle = files[start_cycle:end_cycle]

        with load_netcdfs(
            files_for_cycle.tolist(),
            data_folder / "misc",
            load_wind=with_wind,
        ) as ds:
            ds[STREAMFUNCTION] = (
                compute_streamfunction_with_atmospheric_pressure_xy_avg(
                    ds[SSH],
                    ds[ATMOS_PRESSURE],
                    config.physics.rho,
                    g_prime[0].item(),
                    remove_avgs=True,
                )
            )

            psi0_filt_da, psis_filt_da = filter_streamfunction(
                ds[STREAMFUNCTION],
                params["sigma_ic"],
                params["sigma_bc"],
            )
            ds["psi_filt"] = psis_filt_da

            with logger.timeit("Interpolating dataset"):
                psi0_filt_da = psi_regridder(
                    psi0_filt_da, output_chunks=(-1, -1)
                )
                ds_interp = psi_regridder(
                    ds[
                        [STREAMFUNCTION, "psi_filt"]
                        + [ZONAL_WIND_10M, MERIDIONAL_WIND_10M] * with_wind
                    ],
                    output_chunks=(-1, -1),
                )

        with logger.timeit("Building tensors"):
            psi0 = da_to_tensor(psi0_filt_da, **specs) / f0
            psis_f = da_to_tensor(ds_interp["psi_filt"], **specs) / f0

            t0 = ds_interp[TIME][0]
            times = (ds_interp[TIME] - t0).dt.total_seconds().to_numpy()
            times = torch.tensor(times, **specs)

        fields_basis, ic, bcs_bases = setup(
            c, output, params["model_type"], space_interior
        )
        times = torch.arange(data_n_steps, **specs) * data_dt

        zeros = crop(torch.zeros_like(space_interior.psi.xy.x), 2)

        psi_bcs_f = torch.stack(
            [extract_wide_psi_bc(psi[0, 0], b).expand(zeros) for psi in psis_f]
        )

        if bcs_bases:
            psi_bcs_pert = torch.stack(
                [
                    retrieve_bc(space_2d, bcs_bases, t, width=6).expand(zeros)
                    for t in times
                ]
            )

        else:
            psi_bcs_pert = torch.stack(
                [torch.zeros_like(psi_bcs_f[0]) for _ in times]
            )

        psi_bcs = psi_bcs_pert + psi_bcs_f

        psi0 = crop(psi0[0, 0], b)
        if ic is None:
            ic_field = torch.zeros_like(space_interior.psi.xy.x)
        else:
            ic_field = ic.localize(*space_interior.psi.xy)

        fig, axs = plots.subplots(2, 3, figsize=(10, 10))
        plots.set_rowtitles(["Boundary conditions", "Initial condition"], axs)

        suptitle = plots.blittable_suptitle(
            (
                f"Season: {params['season']}, "
                f"cycle {step(c + 1, params['cycles'])}"
                f"\nTime: {sec2text(times[0].item())}"
            ),
            fig,
            axs[0, 1],
            y=0.975,
        )

        bcs_pert_max = psi_bcs_pert.abs().max()
        bcs_f_max = psi_bcs_f.abs().max()
        bcs_max = (psi_bcs).abs().max()

        im_bcs_f = plots.imshow(psi_bcs_f[0], ax=axs[0, 0])
        im_bcs_pert = plots.imshow(psi_bcs_pert[0], ax=axs[0, 1])
        im_bcs = plots.imshow(psi_bcs[0], ax=axs[0, 2])

        plots.imshow(psi0, ax=axs[1, 0])
        plots.imshow(ic_field, ax=axs[1, 1])
        plots.imshow(psi0 + ic_field, ax=axs[1, 2])

        plt.tight_layout()

        def update(frame: int) -> tuple[Any]:
            """Update function."""
            suptitle.set_text(
                f"Season: {params['season']}, "
                f"cycle {step(c + 1, params['cycles'])}"
                f"\nTime: {sec2text(times[frame].item())}"
            )
            im_bcs_f.set_array(retrieve_imshow_data(psi_bcs_f[frame]))
            im_bcs_pert.set_array(retrieve_imshow_data(psi_bcs_pert[frame]))
            im_bcs.set_array(retrieve_imshow_data(psi_bcs[frame]))
            return (suptitle, im_bcs_f, im_bcs_pert, im_bcs)

        videos = output.folder / "videos"

        videos.mkdir(parents=True, exist_ok=True)

        anim = FuncAnimation(fig, update, frames=data_n_steps, blit=True)
        anim.save(videos / f"icbcs_cycle_{c + 1}.mp4", fps=15)

        if not fields_basis:
            continue

        fig, axs = plots.subplots(len(fields_basis), 1)

        suptitle = plots.blittable_suptitle(
            (
                f"Season: {params['season']}, "
                f"cycle {step(c + 1, params['cycles'])}"
                f"\nTime: {sec2text(times[0].item())}"
            ),
            fig,
            axs[0, axs.shape[1] // 2],
            y=1.005,
        )

        fields = {k: v(times) for k, v in fields_basis.items()}
        fields_maxs = {k: v.abs().max() for k, v in fields.items()}

        ims = {
            k: plots.imshow(
                v[0],
                ax=axs[0, i],
                vmin=-fields_maxs[k],
                vmax=fields_maxs[k],
                title=k,
            )
            for i, (k, v) in enumerate(fields.items())
        }

        plt.tight_layout()

        def update(frame: int) -> tuple[Artist]:
            """Update function."""
            suptitle.set_text(
                f"Season: {params['season']}, "
                f"cycle {step(c + 1, params['cycles'])}"
                f"\nTime: {sec2text(times[frame].item())}"
            )
            for k, v in ims.items():
                v.set_array(retrieve_imshow_data(fields[k][frame]))

            return suptitle, *tuple(ims.values())

        videos = output.folder / "videos"

        videos.mkdir(parents=True, exist_ok=True)

        anim = FuncAnimation(fig, update, frames=data_n_steps, blit=True)
        anim.save(videos / f"fields_cycle_{c + 1}.mp4", fps=15)
