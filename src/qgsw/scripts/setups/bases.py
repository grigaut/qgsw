"""Basis setup."""

from pathlib import Path

import numpy as np
import torch

from qgsw.cli import OptimBasisParser
from qgsw.decomposition.base import SpaceDecomposition
from qgsw.decomposition.config import BASIS_CONFIGS
from qgsw.decomposition.core import Basis, build_basis_from_config
from qgsw.decomposition.vardyn.core import MIOSTBasis, VDBasis
from qgsw.models.names import ModelName
from qgsw.models.qg.psiq.modified.forced import (
    QGPSIQForced,
    QGPSIQForcedSurfML,
    QGPSIQRGPsi2TransportDR,
    QGPSIQTot,
)
from qgsw.models.sv.core import SurfaceVorticity
from qgsw.scripts.setups.boundaries import BCBasisNames
from qgsw.spatial.core.discretization import SpaceDiscretization2D


def retrieve_bases_params(
    model_type: str,
    basis_dynamical: OptimBasisParser | None,
    basis_external: OptimBasisParser | None,
    basis_psi_a: OptimBasisParser | None = None,
    basis_chi_a: OptimBasisParser | None = None,
) -> dict[str, OptimBasisParser]:
    """Build bases types dict.

    Args:
        model_type (str): Model type.
        basis_dynamical (OptimBasisParser): Dynamical basis.
        basis_external (OptimBasisParser): External basis.
        basis_psi_a (OptimBasisParser): Ageostrophic stream function basis.
        basis_chi_a (OptimBasisParser): Ageostrophic potential basis.

    Raises:
        ValueError: If the model type is not recognised.

    Returns:
        dict[str, OptimBasisParser]: Bases types mapping.
    """
    if model_type == ModelName.RG0:
        return {}
    without_bdyn = basis_dynamical.type is None
    without_bext = basis_external.type is None
    without_bpsi = basis_psi_a.type is None
    without_bchi = basis_chi_a.type is None
    if (
        model_type == QGPSIQRGPsi2TransportDR.get_type()
        or model_type == QGPSIQTot.get_type()
    ):
        if without_bdyn:
            msg = "Dynamical basis was not given to script."
            raise ValueError(msg)
        return {"dynamical": basis_dynamical}
    if model_type == QGPSIQForced.get_type():
        if without_bext:
            msg = "External basis was not given to script."
            raise ValueError(msg)
        return {"external": basis_external}
    if model_type == QGPSIQForcedSurfML.get_type():
        if (without_bdyn) and (without_bext):
            msg = "Both dynamical and external bases must be given to script."
            raise ValueError(msg)
        return {"dynamical": basis_dynamical, "external": basis_external}
    if model_type == SurfaceVorticity.get_type():
        if (without_bpsi) and (without_bchi):
            msg = "Both psi_a and chi_a bases must be given to script."
            raise ValueError(msg)
        return {"psi": basis_psi_a, "chi": basis_chi_a}
    msg = f"Unsupported model_type: {model_type}."
    raise ValueError(msg)


def retrieve_icbc_bases_params(
    basis_ic: OptimBasisParser,
    basis_bc: OptimBasisParser,
) -> dict[str, OptimBasisParser]:
    """Retrieve IC and BC bases.

    Args:
        basis_ic (OptimBasisParser): Parser for IC.
        basis_bc (OptimBasisParser): Parser for BC.

    Returns:
        dict[str, OptimBasisParser]: Bases mapping.
    """
    return {
        "ic": basis_ic,
        BCBasisNames.TOP.value: basis_bc,
        BCBasisNames.BOTTOM.value: basis_bc,
        BCBasisNames.LEFT.value: basis_bc,
        BCBasisNames.RIGHT.value: basis_bc,
    }


def setup_basis(
    basis_type: dict[str, OptimBasisParser],
    lon_lat: tuple[np.ndarray, np.ndarray] | None,
    space: SpaceDiscretization2D,
    dt: float,
    n_steps: int,
    exp_cov: float,
    file_aux: Path | None,
    filec_aux: Path | None,
    *,
    wide_bc: bool = True,
) -> tuple[
    dict[str, Basis | SpaceDecomposition], dict[str, dict[str, torch.Tensor]]
]:
    """Setup basis.

    Args:
        basis_type (str): Bassi type.
        lon_lat (tuple[np.ndarray, np.ndarray]): Longitude, latitudes.
        space (SpaceDiscretization2D): Space.
        dt (float): Timestep.
        n_steps (int): Number of steps.
        exp_cov (float): Exponent for Wavelet and GaussianExp basis covariance.
        file_aux (Path): Path to file
        filec_aux (Path): Path to file
        wide_bc (bool, optional): Whether wide bc is considered,
            defaults to True.

    Returns:
        tuple[
            dict[str, Basis | SpaceDecomposition],
            dict[str, dict[str, torch.Tensor]]
        ]: Basis and corresponding
        covariances.
    """
    bases = {}
    Qs = {}
    for k, b in basis_type.items():
        v = b.type
        basis_config = BASIS_CONFIGS[v]
        if v in [MIOSTBasis.type, VDBasis.type]:
            basis_config["file_aux"] = file_aux
            basis_config["filec_aux"] = filec_aux
        basis, Q = build_basis_from_config(
            basis_config,
            lon_lat,
            space,
            dt,
            n_steps,
            exp_cov,
            basis_name=k,
            wide_bc=wide_bc,
        )
        bases[k] = basis
        Qs[k] = Q
    return bases, Qs
