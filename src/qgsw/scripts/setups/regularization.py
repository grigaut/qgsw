"""Regularization setups."""

from collections.abc import Callable

import torch

from qgsw.cli import DynamicalRegularizationParser, OptimBasisParser
from qgsw.decomposition.coefficients import DecompositionCoefs
from qgsw.physics.coriolis.beta_plane import BetaPlane
from qgsw.scripts.regularization import (
    compute_div_dynamical_regularization_func,
    compute_lap_dynamical_regularization_func,
    compute_qg_dynamical_regularization_func,
)
from qgsw.scripts.setups.types import Bases
from qgsw.spatial.core.discretization import SpaceDiscretization2D

DynRegFn = Callable[[torch.Tensor, torch.Tensor, torch.Tensor], torch.Tensor]


def setup_background_regs(
    bases_parsers: dict[str, OptimBasisParser],
) -> dict[str, Callable[[DecompositionCoefs], torch.Tensor]]:
    """Setup background regularizations.

    Args:
        bases_parsers (dict[str, OptimBasisParser]): bases parsers.
        Qs (dict[str, dict[str, torch.Tensor]]): Covariances.

    Returns:
        dict[str, Callable[[DecompositionCoefs], torch.Tensor]]: Regularization
            functions mapping.
    """
    fns = {}
    for k, basis in bases_parsers.items():
        if basis.with_background:
            fns[k] = background_reg()
    return fns


def setup_dynamical_regs(
    dyn_regs: dict[str, DynamicalRegularizationParser],
    bases: Bases,
    A: torch.Tensor,
    space: SpaceDiscretization2D,
    beta_plane: BetaPlane,
    beta_effect: torch.Tensor,
    T: float = 1,
    *,
    wide: bool = False,
) -> dict[str, DynRegFn]:
    """Setup dynamical rgeularizations.

    Args:
        dyn_regs (dict[str, DynamicalRegularizationParser]): Dynamical
            regularizations.
        bases (Bases): Bases.
        A (torch.Tensor): Stretching matrix.
        space (SpaceDiscretization2D): Space.
        beta_plane (BetaPlane): Beta plane.
        beta_effect (torch.Tensor): Beta effect.
        T (float, optional): Time scale (L/U). Defaults to 1.
        wide (bool, optional): Whether to use wide stencil or not.
            Defaults to False.

    Returns:
        dict[ str, DynRegFn ]:
            Mapping reg_name -> reg function.
    """
    fns = {}
    for k, dyn in dyn_regs.items():
        if dyn.reg:
            fns[k] = DYN_FNS_MAPPINGS[k](
                bases, A, space, beta_plane, beta_effect, T, wide=wide
            )
    return fns


def background_reg() -> Callable[[], torch.Tensor]:
    """Backgroung regularization.

    Args:
        Q (dict[int, torch.Tensor]): Covariances.

    Returns:
        Callable[[DecompositionCoefs], torch.Tensor]: Regularization function.
    """

    def compute_reg(coefs: DecompositionCoefs) -> torch.Tensor:
        return torch.concatenate(
            [c.square().flatten() for c in coefs.values()]
        ).sum()

    return compute_reg


def qg_dynamical_reg(
    bases: Bases,
    A: torch.Tensor,
    space: SpaceDiscretization2D,
    beta_plane: BetaPlane,
    beta_effect: torch.Tensor,
    T: float,
    *,
    wide: bool,
) -> DynRegFn:
    """Dynamical regularization.

    Args:
        bases (Bases): Bases.
        A (torch.Tensor): Stretching matrix.
        space (SpaceDiscretization2D): Space.
        beta_plane (BetaPlane): Beta plane.
        beta_effect (torch.Tensor): Beta-effect.
        y0 (float): Reference
        T (float): Time scale (L/U).
        wide (bool): Whether to use wide stencil flux computation method or not.

    Returns:
        DynRegFn: Regularization function.
    """  # noqa: E501
    return compute_qg_dynamical_regularization_func(
        bases["dynamical"],
        A,
        space,
        beta_plane,
        beta_effect,
        scale=1 / T**2,
        wide=wide,
    )


def div_dynamical_reg(
    bases: Bases,
    A: torch.Tensor,  # noqa: ARG001
    space: SpaceDiscretization2D,
    beta_plane: BetaPlane,
    beta_effect: torch.Tensor,
    T: float,
    *,
    wide: bool,
) -> DynRegFn:
    """Dynamical regularization.

    Args:
        bases (Bases): Bases.
        A (torch.Tensor): Stretching matrix.
        space (SpaceDiscretization2D): Space.
        beta_plane (BetaPlane): Beta plane.
        beta_effect (torch.Tensor): Beta-effect.
        y0 (float): Reference
        T (float): Time scale (L/U).
        wide (bool): Whether to use wide stencil flux computation method or not.

    Returns:
        Callable[[torch.Tensor, torch.Tensor], torch.Tensor]: Regularization function.
    """  # noqa: E501
    fn = compute_div_dynamical_regularization_func(
        bases["psi"],
        bases["chi"],
        space,
        beta_plane,
        beta_effect,
        scale=1 / T**2,
        wide=wide,
    )
    return lambda psi1, dpsi1, time: fn(psi1, time)  # noqa: ARG005


def lap_dynamical_reg(
    bases: Bases,
    A: torch.Tensor,  # noqa: ARG001
    space: SpaceDiscretization2D,
    beta_plane: BetaPlane,  # noqa: ARG001
    beta_effect: torch.Tensor,  # noqa: ARG001
    T: float,
    *,
    wide: bool,
) -> DynRegFn:
    """Dynamical regularization.

    Args:
        bases (Bases): Bases.
        A (torch.Tensor): Stretching matrix.
        space (SpaceDiscretization2D): Space.
        beta_plane (BetaPlane): Beta plane.
        beta_effect (torch.Tensor): Beta-effect.
        y0 (float): Reference
        T (float): Time scale (L/U).
        wide (bool): Whether to use wide stencil flux computation method or not.

    Returns:
        Callable[[torch.Tensor, torch.Tensor], torch.Tensor]: Regularization function.
    """  # noqa: E501
    fn = compute_lap_dynamical_regularization_func(
        bases["dynamical"], space, scale=1 / T, wide=wide
    )
    return lambda psi1, dpsi1, time: fn(time)  # noqa: ARG005


DYN_FNS_MAPPINGS = {
    "qg": qg_dynamical_reg,
    "div": div_dynamical_reg,
    "lap": lap_dynamical_reg,
}
