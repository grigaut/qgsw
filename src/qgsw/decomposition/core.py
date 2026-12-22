"""Core function to build a decomposition."""

from math import sqrt
from typing import Any

import numpy as np
import torch

from qgsw.decomposition.base import SpaceDecomposition, SpaceTimeDecomposition
from qgsw.decomposition.exp_exp.core import (
    GaussianExpBasis,
    GaussianSpaceBasis,
)
from qgsw.decomposition.exp_exp.param_generator import (
    gaussian_exp_field,
    gaussian_space_field,
)
from qgsw.decomposition.supports.space.base import SpaceSupportFunction
from qgsw.decomposition.supports.time.base import TimeSupportFunction
from qgsw.decomposition.taylor.core import TaylorFullFieldBasis
from qgsw.decomposition.taylor_exp.core import TaylorExpBasis
from qgsw.decomposition.vardyn.core import VDBasis
from qgsw.decomposition.vardyn.param_generators import vardyn_like_params
from qgsw.decomposition.wavelets.core import WaveletBasis
from qgsw.decomposition.wavelets.param_generators import dyadic_decomposition
from qgsw.scripts.setups.boundaries import BCBasisNames, retrieve_bc_grids
from qgsw.spatial.core.discretization import SpaceDiscretization2D

Basis = SpaceTimeDecomposition[SpaceSupportFunction, TimeSupportFunction]

BASES: dict[str, type[Basis]] = {
    WaveletBasis.type: WaveletBasis,
    TaylorExpBasis.type: TaylorExpBasis,
    TaylorFullFieldBasis.type: TaylorFullFieldBasis,
    GaussianExpBasis.type: GaussianExpBasis,
    VDBasis.type: VDBasis,
}
SPACE_BASES: dict[str, type[SpaceDecomposition]] = {
    GaussianSpaceBasis.type: GaussianSpaceBasis,
}


def build_basis_from_params_dict(params: dict[str, Any]) -> Basis:
    """Build the right basis given params.

    Args:
        params (dict[str, Any]): Basis parameters (output of Basis.get_params).

    Returns:
        Basis: Corresponding basis.
    """
    return BASES[params["type"]].from_params(params)


def build_space_basis_from_params_dict(
    params: dict[str, Any],
) -> SpaceDecomposition:
    """Build the right basis given params.

    Args:
        params (dict[str, Any]): Basis parameters (output of Basis.get_params).

    Returns:
        SpaceDecomposition: Corresponding basis.
    """
    return SPACE_BASES[params["type"]].from_params(params)


def create_basis(
    config: dict[str, Any],
    lon_lat: tuple[np.ndarray, np.ndarray] | None,
    xx: torch.Tensor,
    yy: torch.Tensor,
    dx: float,
    dy: float,
    dt: float,
    n_steps: int,
    exp_cov: float,
) -> tuple[Basis, dict[str, torch.Tensor]]:
    """Create basis.

    Args:
        config (dict[str, Any]): Basis configuration.
        lon_lat (tuple[np.ndarray, np.ndarray] | None): Longitude / latitude.
        xx (torch.Tensor): X reference.
        yy (torch.Tensor): Y reference.
        dx (float): Dx.
        dy (float): Dy.
        dt (float): Dt.
        n_steps (int): Number of steps.
        exp_cov (float): Covariance exponent.

    Raises:
        ValueError: If lon / lat are missing.
        ValueError: If basis type is not recognized.

    Returns:
        tuple[Basis, dict[str, torch.Tensor]]: Basis, Covariances.
    """
    basis_kwargs = {}
    match bt := config["type"]:
        case VDBasis.type:
            if lon_lat is None:
                msg = "VDBasis can not be built without lon/lat values."
                raise ValueError(msg)
            space_params, time_params, basis_kwargs, Q = vardyn_like_params(
                config, *lon_lat, dt, n_steps
            )
            n_theta = basis_kwargs.pop("n_theta")
            basis = VDBasis(space_params, time_params, **basis_kwargs)
            basis.n_theta = n_theta
        case WaveletBasis.type:
            space_params, time_params = dyadic_decomposition(
                config,
                xx,
                yy,
                Lt_max=(n_steps + 1) * dt,
            )
            basis = WaveletBasis(space_params, time_params, **basis_kwargs)
            basis.n_theta = config["n_theta"]
            Q = {
                k: torch.ones(s, **basis.specs)
                * sqrt(
                    space_params[k]["sigma_x"]
                    * space_params[k]["sigma_y"]
                    / dx
                    / dy
                )
                ** ((exp_cov) / 2)
                for k, s in basis.shapes().items()
            }

        case GaussianExpBasis.type:
            space_params, time_params = gaussian_exp_field(
                config, xx, yy, (n_steps + 1) * dt
            )
            basis = GaussianExpBasis(space_params, time_params, **basis_kwargs)
            Q = {
                k: torch.ones(s, **basis.specs)
                * sqrt(
                    space_params[k]["sigma_x"]
                    * space_params[k]["sigma_y"]
                    / dx
                    / dy
                )
                ** ((exp_cov) / 2)
                for k, s in basis.shapes().items()
            }
        case GaussianSpaceBasis.type:
            space_params = gaussian_space_field(config, xx, yy)
            basis = GaussianSpaceBasis(space_params, **basis_kwargs)
            Q = {
                k: torch.ones(s, **basis.specs)
                * sqrt(
                    space_params[k]["sigma_x"]
                    * space_params[k]["sigma_y"]
                    / dx
                    / dy
                )
                ** ((exp_cov) / 2)
                for k, s in basis.shapes().items()
            }

        case _:
            msg = f"Unrecognised basis type: {bt}."
            raise ValueError(msg)
    return basis, Q


def build_basis_from_config(
    config: dict[str, Any],
    lon_lat: tuple[np.ndarray, np.ndarray] | None,
    space: SpaceDiscretization2D,
    dt: float,
    n_steps: int,
    exp_cov: float = 1,
    *,
    basis_name: str,
    wide_bc: bool = True,
) -> tuple[Basis, dict[str, torch.Tensor]]:
    """Build basis given configuration and parameters.

    Args:
        config (dict[str, Any]): Basis configuration.
        lon_lat (tuple[np.ndarray, np.ndarray]): Longitude, latitudes
        space (SpaceDiscretization2D): Cartesian Xs and Ys grids.
        dt (float): Timestep
        n_steps (int): Number of steps.
        exp_cov (float): Exponent for WaveletBasis and GaussianExpBasis
            covariance.
        basis_name (str): Name of the basis.
        wide_bc (bool, optional): Whether wide bc is considered,
            defaults to True.

    Raises:
        ValueError: If the basis type is not recognised.

    Returns:
        tuple[Basis, dict[str, torch.Tensor]]: Basis, Q
    """
    width_for_bc = 6 if wide_bc else 4
    match basis_name:
        case BCBasisNames.TOP.value:
            bc_x, bc_y = retrieve_bc_grids(*space.psi.xy, width_for_bc)
            xx, yy = bc_x.top, bc_y.top
        case BCBasisNames.BOTTOM.value:
            bc_x, bc_y = retrieve_bc_grids(*space.psi.xy, width_for_bc)
            xx, yy = bc_x.bottom, bc_y.bottom
        case BCBasisNames.LEFT.value:
            bc_x, bc_y = retrieve_bc_grids(*space.psi.xy, width_for_bc)
            xx, yy = bc_x.left, bc_y.left
        case BCBasisNames.RIGHT.value:
            bc_x, bc_y = retrieve_bc_grids(*space.psi.xy, width_for_bc)
            xx, yy = bc_x.right, bc_y.right
        case _:
            xx, yy = space.psi.xy

    return create_basis(
        config,
        lon_lat,
        xx,
        yy,
        space.dx,
        space.dy,
        dt,
        n_steps,
        exp_cov,
    )
