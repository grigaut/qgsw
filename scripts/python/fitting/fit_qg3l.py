"""Variational analysis."""

# ruff: noqa: B023

from __future__ import annotations

import gc
import os
import sys
import time
from pathlib import Path

import torch

from qgsw.cli import (
    DynamicalRegularizationParser,
    OptimBasisParser,
    OptimParamParser,
    ScriptsArgsParser,
    parse_presets,
    parse_run_id,
)
from qgsw.configs.core import Configuration
from qgsw.decomposition.coefficients import DecompositionCoefs
from qgsw.exceptions import BackwardPassError
from qgsw.fields.variables.tuples import UVH
from qgsw.forcing.wind import WindForcing
from qgsw.logging import getLogger, setup_root_logger
from qgsw.logging.environments import in_oar
from qgsw.logging.utils import box, sec2text, step
from qgsw.masks import Masks
from qgsw.models.qg.psiq.core import QGPSIQ
from qgsw.models.qg.stretching_matrix import compute_A
from qgsw.models.qg.uvh.projectors.core import QGProjector
from qgsw.models.sv.core import SurfaceVorticity
from qgsw.observations import FullDomainMask, SatelliteTrackMask
from qgsw.optim.optimizers import (
    EarlyStopError,
    LossPlateauError,
    build_optimizer,
)
from qgsw.optim.utils import TrackParams
from qgsw.plots.live_plots import LivePlot
from qgsw.scripts.boundaries import (
    extract_psi_bc,
    extract_wide_psi_bc,
)
from qgsw.scripts.loss import mse
from qgsw.scripts.model_interactions import get_As, get_psi_g, init_model
from qgsw.scripts.output import (
    build_output_folder,
    create_output_folder,
    track_output,
)
from qgsw.scripts.parameterizations import kappa_to_alpha
from qgsw.scripts.pv import build_pv_funcs
from qgsw.scripts.setups.bases import retrieve_bases_params, setup_basis
from qgsw.scripts.setups.callbacks import (
    pre_cycle_bases_setup,
)
from qgsw.scripts.setups.model import setup_model
from qgsw.scripts.setups.optim import init_optim_params
from qgsw.scripts.setups.regularization import (
    setup_background_regs,
    setup_dynamical_regs,
)
from qgsw.scripts.setups.scaling import retrieve_scaling_func
from qgsw.spatial.core.discretization import (
    SpaceDiscretization3D,
)
from qgsw.specs import defaults
from qgsw.utils import covphys
from qgsw.utils.reshaping import crop

torch.backends.cudnn.deterministic = True
torch.set_grad_enabled(False)
b = 4

if __name__ == "__main__":
    ## Config

    presets = parse_presets()
    run_id = parse_run_id()

    args = ScriptsArgsParser.va_setup(
        prefix_default="QG3L",
        cycles_default=4,
    )
    args.add_no_reg()
    args.add_indices()
    args.add_perturbed_params()
    args.set_presets(presets)
    args.retrieve()

    basis_dyn = OptimBasisParser("basis-dyn")
    basis_dyn.set_presets(presets)
    basis_dyn.retrieve()
    basis_ext = OptimBasisParser("basis-ext")
    basis_ext.set_presets(presets)
    basis_ext.retrieve()
    basis_psi = OptimBasisParser("basis-psi")
    basis_psi.set_presets(presets)
    basis_psi.retrieve()
    basis_chi = OptimBasisParser("basis-chi")
    basis_chi.set_presets(presets)
    basis_chi.retrieve()
    alpha_parser = OptimParamParser("alpha")
    alpha_parser.set_presets(presets)
    alpha_parser.retrieve()
    reg_qg = DynamicalRegularizationParser("dyn-qg")
    reg_qg.set_presets(presets)
    reg_qg.retrieve()

    reg_div = DynamicalRegularizationParser("dyn-div")
    reg_div.set_presets(presets)
    reg_div.retrieve()
    reg_lap = DynamicalRegularizationParser("dyn-lap")
    reg_lap.set_presets(presets)
    reg_lap.retrieve()

    with_reg = not args.no_reg
    with_obs_track = args.obs_track
    with_wind = not args.no_wind

    specs = defaults.get()

    setup_root_logger(args.verbose)
    logger = getLogger(__name__)

    bases_parsers = retrieve_bases_params(
        args.model_type, basis_dyn, basis_ext, basis_psi, basis_chi
    )

    dyn_regs = {"qg": reg_qg, "lap": reg_lap, "div": reg_div}

    ROOT_PATH = Path(__file__).parent.parent.parent.parent
    config = Configuration.from_toml(ROOT_PATH.joinpath(args.config))

    output_folder = create_output_folder(
        config.io.output.directory,
        prefix=args.prefix + "_" + args.model_type,
        mkdir=not args.dry_run,
    )

    output = build_output_folder(output_folder, dry_run=args.dry_run)
    output.copy_config(ROOT_PATH.joinpath(args.config))
    tracking_file = track_output(output, run_id)

    # Simulation parameters
    dt = 7200
    n_steps_per_cyle = 250
    comparison_interval = args.comparison
    n_cycles = args.cycles

    ## Areas

    indices = args.indices
    imin, imax, jmin, jmax = indices
    psi_slices_w = [
        slice(imin - b, imax + b + 1),
        slice(jmin - b, jmax + b + 1),
    ]

    def extract_psi_w(psi: torch.Tensor) -> torch.Tensor:
        """Extract psi."""
        return psi[..., psi_slices_w[0], psi_slices_w[1]]

    space = SpaceDiscretization3D.from_config(
        config.space,
        config.model,
    )

    space_slice = space.remove_h().slice(imin, imax + 1, jmin, jmax + 1)

    space_slice_wide = space.remove_h().slice(
        imin - b, imax + b + 1, jmin - b, jmax + b + 1
    )

    separation = int(args.separation * dt / 3600 / 24)

    ## Observations

    if with_obs_track:
        obs_mask = SatelliteTrackMask(
            space_slice.psi.xy.x,
            space_slice.psi.xy.y,
            track_width=100000,
            track_interval=500000,
            theta=torch.pi / 12,
            full_coverage_time=20 * 3600 * 24,
        )
        if args.comparison != 1:
            msg = (
                "Using Satellite track, comparison interval "
                "inferred from tracks trajectory."
            )
            logger.warning(box(msg, style="="))
        n_obs = obs_mask.compute_obs_nb(n_steps_per_cyle, dt)
        msg_obs = (
            "Surface observed along satellite tracks,"
            f" {n_obs} pixels observed."
        )
    else:
        obs_mask = FullDomainMask(
            space_slice.psi.xy.x,
            space_slice.psi.xy.y,
            dt=args.comparison * dt,
        )
        msg_obs = (
            f"Full surface observed every {sec2text(args.comparison * dt)}"
        )

    ## Regularization

    if with_reg:
        bases_parsers_ = {
            k: b for k, b in bases_parsers.items() if "bc:" not in k
        }
        if "bc:top" in bases_parsers:
            bases_parsers_["bc:top"] = bases_parsers["bc:top"]
        bases_bkg = {k: b.with_background for k, b in bases_parsers_.items()}
        bases_gammas = {k: b.gamma for k, b in bases_parsers_.items()}
        regs = {k: b.reg for k, b in dyn_regs.items()}
        dyn_gammas = {k: b.gamma for k, b in dyn_regs.items()}
        msg_reg = (
            f"[Dynamical regularization] {regs}"
            f"\n\twith ɣ_reg = {dyn_gammas}"  # noqa: RUF001
            f"\n[Background regularization] {bases_bkg}"
            f"\n\twith ɣ_reg = {bases_gammas}"  # noqa: RUF001
        )
    else:
        msg_reg = "No regularization."

    ## Logs

    msg_simu = (
        f"Performing {args.cycles} cycles of {n_steps_per_cyle} "
        f"steps with up to {args.optim} optimization steps."
    )
    if args.separation != 0:
        msg_simu += (
            f"\nCycles are separated by {sec2text(separation * 24 * 3600)}."
        )
    msg_area = f"Focusing on i in [{imin}, {imax}] and j in [{jmin}, {jmax}]"
    msg_output = f"Output will be saved to {output.folder}."
    output.params.save(
        args.namespace.__dict__
        | basis_dyn.namespace.__dict__
        | basis_ext.namespace.__dict__
        | basis_psi.namespace.__dict__
        | basis_chi.namespace.__dict__
        | reg_qg.namespace.__dict__
        | reg_lap.namespace.__dict__
        | reg_div.namespace.__dict__
    )

    logger.info(
        box(msg_simu, msg_area, msg_obs, msg_reg, msg_output, style="=")
    )

    if args.model_type == "RG0":
        msg = "RG0 -> No optimization required"
        logger.info(box(msg))

        output.results.save([None] * n_cycles)
        output.basis.save([None] * n_cycles)
        output.optim.save(
            [{"oar": {"id": os.environ["OAR_JOB_ID"]} if in_oar() else None}]
            * n_cycles
        )

        sys.exit(0)

    # Parameters

    H = config.model.h
    g_prime = config.model.g_prime
    beta_plane = config.physics.beta_plane
    bottom_drag_coef = config.physics.bottom_drag_coefficient
    slip_coef = config.physics.slip_coef

    P = QGProjector(
        A=compute_A(H=H, g_prime=g_prime),
        H=H.unsqueeze(-1).unsqueeze(-1),
        space=space,
        f0=beta_plane.f0,
        masks=Masks.empty(
            nx=config.space.nx,
            ny=config.space.ny,
        ),
    )
    dx, dy = space.dx, space.dy

    wind = WindForcing.from_config(
        config.windstress,
        config.space,
        config.physics,
    )
    tx, ty = wind.compute()

    uvh0 = UVH.from_file(config.simulation.startup.file)

    U: float = (
        (uvh0.u[0, 0].max() ** 2 + uvh0.v[0, 0].max() ** 2).sqrt().item()
    )
    L: float = dx.item()
    T: float = L / U

    psi_start = P.compute_p(covphys.to_cov(uvh0, dx, dy))[0] / beta_plane.f0

    # Reference model

    model_3l = QGPSIQ(
        space_2d=space.remove_h(),
        H=H,
        beta_plane=config.physics.beta_plane,
        g_prime=g_prime,
    )
    model_3l.set_wind_forcing(tx, ty)
    model_3l.bottom_drag_coef = bottom_drag_coef
    model_3l.slip_coef = slip_coef
    model_3l.dt = dt
    y0 = model_3l.y0

    model_3l.reset_time()
    model_3l.set_psi(psi_start)

    y_wide = space_slice_wide.q.xy.y[0, :].unsqueeze(0)
    beta_effect_wide = beta_plane.beta * (y_wide - y0)

    if args.perturbed_params:
        msg = "Using perturbed params."
        logger.info(box(msg))
        H1_, H2_, H3_ = 150, 1350, 2600
        g1_, g2_, g3_ = g_prime[0], g_prime[1] * 1, g_prime[2]
    else:
        H1_, H2_, H3_ = H[0], H[1], H[2]
        g1_, g2_, g3_ = g_prime[0], g_prime[1], g_prime[2]

    # Model
    model = setup_model(
        args.model_type,
        space_slice,
        torch.tensor([H1_, H2_, H3_], **specs),
        torch.tensor([g1_, g2_, g2_], **specs),
        beta_plane,
        dt,
        config.physics.slip_coef,
    )
    model.y0 = y0
    if not args.no_wind:
        model.set_wind_forcing(
            tx[imin:imax, jmin : jmax + 1], ty[imin : imax + 1, jmin:jmax]
        )
    alpha_parser.optim = alpha_parser.optim and model.implements_alpha
    # PV computation
    build_q_rg = build_pv_funcs(
        dx,
        dy,
        beta_plane.f0,
        beta_effect_wide * (args.model_type != SurfaceVorticity.get_type()),
        b,
        space_slice_wide.nx,
    )

    outputs = {"results": [], "optim": [], "basis": []}

    L: float = dx.item()

    for c in range(args.cycles):
        time0 = time.time()
        torch.cuda.reset_peak_memory_stats()

        times = [model_3l.time.item()]

        psi0 = extract_psi_w(model_3l.psi[:, :1])
        psi0_mean = psi0[:, :1].mean()
        var_psi = crop(psi0, b).var()
        psi_bc = extract_psi_bc(psi0, b)

        psi_bcs = [psi_bc]
        psi_bcs_w = [extract_wide_psi_bc(psi0, b, clone=True)]

        mask = obs_mask.at_time(torch.tensor(0 * dt, **specs)).ravel()
        tm = [
            (crop(psi0, b).ravel()[mask], mask)
            if mask.sum() != 0
            else (None, None)
        ]

        for n in range(1, n_steps_per_cyle):
            model_3l.step()

            times.append(model_3l.time.item())

            psi = extract_psi_w(model_3l.psi[:, :1])

            mask = obs_mask.at_time(torch.tensor(n * dt, **specs)).ravel()
            tm.append(
                (crop(psi, b).ravel()[mask], mask)
                if mask.sum() != 0
                else (None, None),
            )
            psi_bcs.append(extract_psi_bc(psi, b))
            psi_bcs_w.append(extract_wide_psi_bc(psi, b, clone=True))
        psis, masks_psi = zip(*tm)
        msg = f"Cycle {step(c + 1, n_cycles)}: Model spin-up completed."
        logger.info(box(msg, style="round"))

        bases, Qs = setup_basis(
            bases_parsers,
            None,
            space_slice,
            dt,
            n_steps_per_cyle,
            1,
            None,
            None,
        )

        orders = {k: basis.order for k, basis in bases.items()}

        msg = f"Using bases of order {orders}"
        logger.info(msg)

        coefs = {
            k: DecompositionCoefs.zeros_like(basis.generate_random_coefs())
            for k, basis in bases.items()
        }

        coefs_params, alpha_param, _ = init_optim_params(
            bases_parsers,
            coefs,
            alpha_parser=alpha_parser,
            wind_parser=None,
        )

        coefs_scaling_fns = retrieve_scaling_func(bases_parsers, Qs)
        for k, coef in coefs_params.items():
            coef.with_scaling(coefs_scaling_fns[k])

        tensor_params = {"alpha": alpha_param.with_scaling(kappa_to_alpha)}

        params_tracker = TrackParams(coefs_params, tensor_params)
        numel = params_tracker.get_optim_numel()
        msg = f"Control vector contains {numel} elements."
        logger.info(box(msg, style="round"))

        optimizer = build_optimizer(
            args.optimizer, params_tracker.get_optim_list()
        )
        optimizer.max_epoch = args.optim
        optimizer.cycle = c
        optimizer.max_cycle = n_cycles

        live_plot = LivePlot(model, active=args.live_plot)

        def closure(*args, **kwargs) -> torch.Tensor:  # noqa: ANN002, ANN003, ARG001
            """Closure for optimizer."""
            model.reset_time()

            coefs_scaled, tensors = params_tracker.retrieve_scaled()

            pre_cycle_bases_setup(model, bases, coefs_scaled, tensors["alpha"])

            dyn_fns = setup_dynamical_regs(
                dyn_regs,
                bases,
                get_As(model)[0],
                space_slice,
                beta_plane,
                beta_effect_wide[..., b:-b],
                T,
                wide=True,
            )
            bkg_reg_fns = setup_background_regs(bases_parsers)

            init_model(model, psi0, psi_bcs, psi_bcs_w, build_q_rg, times, b)

            obs = torch.tensor(0, **specs)
            dyn = torch.tensor(0, **specs)
            bkg = torch.tensor(0, **specs)

            if (p := psis[0]) is not None:
                obs += mse(
                    get_psi_g(model)[0, 0].ravel()[masks_psi[0]],
                    p,
                    variance=var_psi,
                )

            for n in range(1, n_steps_per_cyle):
                psi_ = get_psi_g(model)
                t = model.time.clone()
                model.step()
                psi = get_psi_g(model)
                dpsi = model.dprog.psi
                if with_reg:
                    dyn += sum(
                        dyn_regs[k].gamma * f(psi_, dpsi, t)
                        for k, f in dyn_fns.items()
                    )

                if (p := psis[n]) is not None:
                    obs += mse(
                        psi[0, 0].ravel()[masks_psi[n]], p, variance=var_psi
                    )
            if with_reg:
                bkg += sum(
                    bases_parsers[k].gamma * f(coefs[k])
                    for k, f in bkg_reg_fns.items()
                )
            if torch.isnan(psi).any():
                msg = "Overflow"
                raise OverflowError(msg)
            loss = obs + dyn + bkg
            params_tracker.step(loss)
            live_plot.step()
            try:
                loss.backward()
            except RuntimeError as e:
                raise BackwardPassError from e
            return {
                "tot": loss,
                "obs": obs,
                "dyn": dyn,
                "bkg": bkg,
                "best": params_tracker.best_loss,
            }

        optimizer.set_closure(closure)
        runtime_error = False
        for _ in range(args.optim):
            try:
                optimizer.step()
            except LossPlateauError as e:
                msg = f"{e} at {optimizer.epoch_repr}"
                logger.info(msg)
                params_tracker.restore_best()
                optimizer.restart_from_params(params_tracker.get_optim_list())
                continue
            except EarlyStopError as e:
                msg = f"{e} at {optimizer.epoch_repr}"
                logger.info(msg)
                break
            except (OverflowError, BackwardPassError) as e:
                err_type = (
                    "overflow error"
                    if isinstance(e, OverflowError)
                    else "backward pass error"
                )
                if optimizer.since_restart <= 1:
                    msg = f"Unable to solve {err_type} with optimizer restart."
                    logger.warning(box(msg))
                    runtime_error = True
                    break
                epoch_repr = optimizer.epoch_repr
                msg = f"Restarting optimizer after {err_type} at {epoch_repr}."
                logger.info(msg)
                params_tracker.restore_best()
                optimizer.restart_from_params(params_tracker.get_optim_list())
                msg = "Optimizer restarted from best loss state."
                logger.info(msg)
                continue

        live_plot.close()

        best_loss = params_tracker.best_loss
        msg = f"Optimization completed with loss: {best_loss:>#10.5g}"
        max_mem = torch.cuda.max_memory_allocated() / 1024 / 1024
        msg_mem = f"Max memory allocated: {max_mem:.1f} MB."
        logger.info(box(msg, msg_mem, style="round"))

        best_coefs, best_tensors = params_tracker.retrieve_best_data_scaled()

        outputs["results"].append(
            {
                "cycle": c,
                **best_coefs,
                **best_tensors,
            }
        )
        outputs["basis"].append(
            {"cycle": c, **{k: c.get_params() for k, c in bases.items()}}
        )
        outputs["optim"].append(
            {
                "cycle": c,
                "numel": numel,
                "max_steps": args.optim,
                "nb_steps": optimizer.epoch + 1,
                "loss": best_loss.cpu().item(),
                "max_memory_allocated": max_mem,
                "losses": optimizer.losses,
                "runtime_error": runtime_error,
                "elapsed": time.time() - time0,
                "oar": {"id": os.environ["OAR_JOB_ID"]} if in_oar() else None,
            }
        )

        output.results.save(outputs["results"])
        output.optim.save(outputs["optim"])
        output.basis.save(outputs["basis"])

        msg = f"Outputs saved to {output.folder}"
        logger.info(box(msg, style="="))
        if c == (n_cycles - 1):
            continue
        for _ in range(args.separation):
            model_3l.step()
        if args.separation > 0:
            msg = f"Performed {args.separation} steps before next cycle."
            logger.info(box(msg, style="="))

        torch.cuda.empty_cache()
        gc.collect()
