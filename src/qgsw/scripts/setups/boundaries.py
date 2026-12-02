"""Boundaries correction."""

from __future__ import annotations

from enum import Enum
from typing import TYPE_CHECKING

from qgsw.solver.boundary_conditions.base import Boundaries

if TYPE_CHECKING:
    import torch

    from qgsw.decomposition.core import (
        Basis,
    )
    from qgsw.spatial.core.discretization import SpaceDiscretization2D


def retrieve_bc_grids(
    xx: torch.Tensor, yy: torch.Tensor, width: int
) -> tuple[Boundaries, Boundaries]:
    """Retrieve Boundaries grids.

    Args:
        xx (torch.Tensor): Reference X.
        yy (torch.Tensor): Reference Y.
        width (int): Boundary width.

    Returns:
        tuple[Boundaries, Boundaries]: X boundaries, Y boundaries.
    """
    bc_x = Boundaries.extract(
        xx,
        width - 1,
        -width,
        width - 1,
        -width,
        width=width,
    )
    bc_y = Boundaries.extract(
        yy,
        width - 1,
        -width,
        width - 1,
        -width,
        width=width,
    )
    return bc_x, bc_y


class BCBasisNames(Enum):
    """Boundaries basis names."""

    TOP = "bc:top"
    BOTTOM = "bc:bottom"
    LEFT = "bc:left"
    RIGHT = "bc:right"


enum_mapping = {
    BCBasisNames.TOP.value: "top",
    BCBasisNames.BOTTOM.value: "bottom",
    BCBasisNames.LEFT.value: "left",
    BCBasisNames.RIGHT.value: "right",
}


def retrieve_bc(
    space: SpaceDiscretization2D,
    bases: dict[str, Basis],
    t: torch.Tensor,
    *,
    width: int,
) -> Boundaries:
    """Retrieve boundaries.

    Args:
        space (SpaceDiscretization2D): Space to localize on.
        bases (dict[str, Basis]): Bases mapping.
        t (torch.Tensor): Time to evaluate at.
        width (int): Boundaries width.

    Returns:
        Boundaries: Boundaries.
    """
    bc_x, bc_y = retrieve_bc_grids(*space.psi.xy, width=width)

    localized = {
        enum_mapping[k]: v.localize(
            bc_x.__getattribute__(enum_mapping[k]),
            bc_y.__getattribute__(enum_mapping[k]),
        )(t)
        for k, v in bases.items()
        if k in BCBasisNames
    }

    return Boundaries(**localized)


def get_psi_bc(bc: Boundaries, *, wide_bc: bool = True) -> Boundaries:
    """Retrieve boundaries for stream function.

    Args:
        bc (Boundaries): Wide boundaries.
        wide_bc (bool, optional): Whether wide bc is considered,
            defaults to True.

    Returns:
        Boundaries: Boundaries
    """
    c = 3 if wide_bc else 1

    return Boundaries(
        top=bc.top[..., c:-c, 1:3],
        bottom=bc.bottom[..., c:-c, -3:-1],
        left=bc.left[..., -3:-1, c:-c],
        right=bc.right[..., 1:3, c:-c],
    )
