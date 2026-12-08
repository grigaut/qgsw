"""Taylor series time support with exponential space supports."""

from typing import Any

import torch

from qgsw.decomposition.base import SpaceDecomposition, SpaceTimeDecomposition
from qgsw.decomposition.coefficients import DecompositionCoefs
from qgsw.decomposition.supports.space.gaussian import (
    GaussianSupport,
    NormalizedGaussianSupport,
)
from qgsw.decomposition.supports.time.gaussian import GaussianTimeSupport
from qgsw.specs import defaults


def compute_xys(
    params: dict[str, Any],
    xx: torch.Tensor,
    yy: torch.Tensor,
    *,
    dtype: torch.dtype | None = None,
    device: torch.device | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute space grids.

    Args:
        params (dict[str, Any]): Parameters.
        xx (torch.Tensor): Reference X locations.
        yy (torch.Tensor): Reference Y locations.
        dtype (torch.dtype | None, optional): Data type. Defaults to None.
        device (torch.device | None, optional): Device. Defaults to None.

    Returns:
        tuple[torch.Tensor, torch.Tensor]: X grids, Y grids
    """
    specs = defaults.get(dtype=dtype, device=device)
    centers = params["centers"]
    xc = torch.tensor([c[0] for c in centers], **specs)
    yc = torch.tensor([c[1] for c in centers], **specs)

    x = xx[None, :, :] - xc[:, None, None]
    y = yy[None, :, :] - yc[:, None, None]
    return (x, y)


def retrieve_space_support(
    xx: torch.Tensor,
    yy: torch.Tensor,
    space_params: dict[str, Any],
    *,
    dtype: torch.dtype | None = None,
    device: torch.device | None = None,
) -> NormalizedGaussianSupport:
    """Build space support.

    Args:
        xx (torch.Tensor): X grid.
        yy (torch.Tensor): Y grid.
        space_params (dict[str, Any]): Space parameters.
        dtype (torch.dtype | None, optional): Data type. Defaults to None.
        device (torch.device | None, optional): Device. Defaults to None.

    Returns:
        NormalizedGaussianSupport: Space support function.
    """
    specs = defaults.get(dtype=dtype, device=device)
    sx: float = space_params["sigma_x"]
    sy: float = space_params["sigma_y"]

    x, y = compute_xys(space_params, xx, yy, **specs)

    E = GaussianSupport(x, y, sx, sy)
    return NormalizedGaussianSupport(E)


class GaussianExpBasis(
    SpaceTimeDecomposition[NormalizedGaussianSupport, GaussianTimeSupport]
):
    """Gaussian Time support and Gaussian space support."""

    type = "gaussian-exps"

    def shapes(self) -> dict[int, torch.Size]:  # noqa: D102
        return {
            k: torch.Size((self._time[k]["numel"], self._space[k]["numel"]))
            for k in self._time
        }

    shapes.__doc__ = SpaceTimeDecomposition[
        NormalizedGaussianSupport, GaussianTimeSupport
    ].shapes.__doc__

    def retrieve_space_supports(
        self, xx: torch.Tensor, yy: torch.Tensor
    ) -> dict[int, NormalizedGaussianSupport]:
        """Retrieve space supports.

        Args:
            xx (torch.Tensor): X locations.
            yy (torch.Tensor): Y locations.

        Returns:
            dict[int, NormalizedGaussianSupport]: Space supports mapping.
        """
        return {
            lvl: retrieve_space_support(xx, yy, self._space[lvl], **self.specs)
            for lvl in range(self.order)
        }

    def _build_space(
        self, xx: torch.Tensor, yy: torch.Tensor
    ) -> dict[int, torch.Tensor]:
        fields = {}

        for lvl, c in self._coefs.items():
            e = retrieve_space_support(xx, yy, self._space[lvl], **self.specs)
            fields[lvl] = torch.einsum("tc,cxy->txy", c, e.field)
        return fields

    def _build_space_dx(
        self, xx: torch.Tensor, yy: torch.Tensor
    ) -> dict[int, torch.Tensor]:
        fields = {}

        for lvl, c in self._coefs.items():
            e = retrieve_space_support(xx, yy, self._space[lvl], **self.specs)
            fields[lvl] = torch.einsum("tc,cxy->txy", c, e.dx)
        return fields

    def _build_space_dy(
        self, xx: torch.Tensor, yy: torch.Tensor
    ) -> dict[int, torch.Tensor]:
        fields = {}

        for lvl, c in self._coefs.items():
            e = retrieve_space_support(xx, yy, self._space[lvl], **self.specs)
            fields[lvl] = torch.einsum("tc,cxy->txy", c, e.dy)
        return fields

    def _build_space_dx2(
        self, xx: torch.Tensor, yy: torch.Tensor
    ) -> dict[int, torch.Tensor]:
        fields = {}

        for lvl, c in self._coefs.items():
            e = retrieve_space_support(xx, yy, self._space[lvl], **self.specs)
            fields[lvl] = torch.einsum("tc,cxy->txy", c, e.dx2)
        return fields

    def _build_space_dy2(
        self, xx: torch.Tensor, yy: torch.Tensor
    ) -> dict[int, torch.Tensor]:
        fields = {}

        for lvl, c in self._coefs.items():
            e = retrieve_space_support(xx, yy, self._space[lvl], **self.specs)
            fields[lvl] = torch.einsum("tc,cxy->txy", c, e.dy2)
        return fields

    def _build_space_dx3(
        self, xx: torch.Tensor, yy: torch.Tensor
    ) -> dict[int, torch.Tensor]:
        fields = {}

        for lvl, c in self._coefs.items():
            e = retrieve_space_support(xx, yy, self._space[lvl], **self.specs)
            fields[lvl] = torch.einsum("tc,cxy->txy", c, e.dx3)
        return fields

    def _build_space_dy3(
        self, xx: torch.Tensor, yy: torch.Tensor
    ) -> dict[int, torch.Tensor]:
        fields = {}

        for lvl, c in self._coefs.items():
            e = retrieve_space_support(xx, yy, self._space[lvl], **self.specs)
            fields[lvl] = torch.einsum("tc,cxy->txy", c, e.dy3)
        return fields

    def _build_space_dydx2(
        self, xx: torch.Tensor, yy: torch.Tensor
    ) -> dict[int, torch.Tensor]:
        fields = {}

        for lvl, c in self._coefs.items():
            e = retrieve_space_support(xx, yy, self._space[lvl], **self.specs)
            fields[lvl] = torch.einsum("tc,cxy->txy", c, e.dydx2)
        return fields

    def _build_space_dxdy2(
        self, xx: torch.Tensor, yy: torch.Tensor
    ) -> dict[int, torch.Tensor]:
        fields = {}

        for lvl, c in self._coefs.items():
            e = retrieve_space_support(xx, yy, self._space[lvl], **self.specs)
            fields[lvl] = torch.einsum("tc,cxy->txy", c, e.dxdy2)
        return fields

    def freeze_time_normalization(self, t: torch.Tensor) -> None:
        """Freeze time normalization.

        Args:
            t (torch.Tensor): Time to freeze normalization at.
        """
        self.generate_time_support = lambda time_params, space_fields: (
            self._generate_frozen_time_support(t, time_params, space_fields)
        )

    def unfreeze_time_normalization(self) -> None:
        """Unfreeze time normalization."""
        self.generate_time_support = self._generate_time_support

    def _generate_frozen_time_support(
        self,
        t: torch.Tensor,
        time_params: dict[int, dict[str, Any]],
        space_fields: dict[int, torch.Tensor],
    ) -> GaussianTimeSupport:
        """Generate frozen time support.

        Args:
            t (torch.Tensor): Time to freeze normalization at.
            time_params (dict[int, dict[str, Any]]): Time parameters.
            space_fields (dict[int, torch.Tensor]): Space fields.

        Returns:
            GaussianTimeSupport: Frozen gaussian time support.
        """
        gts = GaussianTimeSupport(time_params, space_fields)
        gts.freeze_normalization(t)
        return gts

    def _generate_time_support(
        self,
        time_params: dict[int, dict[str, Any]],
        space_fields: dict[int, torch.Tensor],
    ) -> GaussianTimeSupport:
        """Generate time support.

        Args:
            time_params (dict[int, dict[str, Any]]): Time parameters.
            space_fields (dict[int, torch.Tensor]): Space fields.

        Returns:
            GaussianTimeSupport: Gaussian time support.
        """
        return GaussianTimeSupport(time_params, space_fields)

    generate_time_support = _generate_time_support


def invert_basis_coefs(
    basis: GaussianExpBasis,
    ys: torch.Tensor,
    ts: torch.Tensor,
    space_xy: tuple[torch.Tensor, torch.Tensor],
) -> tuple[DecompositionCoefs, torch.Tensor]:
    """Retrieve basis coef from inverison of direct field values.

    Args:
        basis (GaussianExpBasis): BAsis, must be or order 1.
        ys (torch.Tensor): Targets.
        ts (torch.Tensor): Times to evaluate at.
        space_xy (tuple[torch.Tensor, torch.Tensor]): Space to evaluate on.

    Raises:
        ValueError: If the basis is not of order 1.

    Returns:
        tuple[DecompositionCoefs, torch.Tensor]: Coefs, residual.
    """
    if basis.type != GaussianExpBasis.type:
        msg = "Inversion is only possible for Gaussian-exps bases."
        raise ValueError(msg)

    if basis.order != 1:
        msg = "Inversion is only possible for order 1 bases."
        raise ValueError(msg)

    if not basis.has_coefs:
        basis.set_coefs(basis.generate_random_coefs())

    S = basis.retrieve_space_supports(*space_xy)[0]
    T = basis.localize(*space_xy).retrieve_supports(ts)[0]

    Z: torch.Tensor = (
        torch.linalg.pinv(T)
        @ ys.flatten(-2, -1)
        @ torch.linalg.pinv(S.field.flatten(-2, -1))
    )

    ys_ = (T @ Z @ S.field.flatten(-2, -1)).reshape(ys.shape)
    res = (ys_ - ys).norm() / ys.norm()
    return DecompositionCoefs.from_dict({0: Z}), res


def invert_basis_coefs_from_laplacian(
    basis: GaussianExpBasis,
    ys: torch.Tensor,
    ts: torch.Tensor,
    space_xy: tuple[torch.Tensor, torch.Tensor],
) -> tuple[DecompositionCoefs, torch.Tensor]:
    """Retrieve basis coef from inverison of laplacian field values.

    Args:
        basis (GaussianExpBasis): BAsis, must be or order 1.
        ys (torch.Tensor): Targets.
        ts (torch.Tensor): Times to evaluate at.
        space_xy (tuple[torch.Tensor, torch.Tensor]): Space to evaluate on.

    Raises:
        ValueError: If the basis is not of order 1.

    Returns:
        tuple[DecompositionCoefs, torch.Tensor]: Coefs, residual.
    """
    if basis.type != GaussianExpBasis.type:
        msg = "Inversion is only possible for Gaussian-exps bases."
        raise ValueError(msg)

    if basis.order != 1:
        msg = "Inversion is only possible for order 1 bases."
        raise ValueError(msg)

    if not basis.has_coefs:
        basis.set_coefs(basis.generate_random_coefs())

    S = basis.retrieve_space_supports(*space_xy)[0]
    T = basis.localize(*space_xy).retrieve_supports(ts)[0]

    Z: torch.Tensor = (
        torch.linalg.pinv(T)
        @ ys.flatten(-2, -1)
        @ torch.linalg.pinv((S.dx2 + S.dy2).flatten(-2, -1))
    )

    ys_ = (T @ Z @ (S.dx2 + S.dy2).flatten(-2, -1)).reshape(ys.shape)
    res = (ys_ - ys).norm() / ys.norm()
    return DecompositionCoefs.from_dict({0: Z}), res


class GaussianSpaceBasis(SpaceDecomposition[NormalizedGaussianSupport]):
    """Gaussian space decomposition."""

    type = "gaussian-space"

    def shapes(self) -> dict[int, torch.Size]:
        """Coefficients shapes."""
        return {k: torch.Size((self._space[k]["numel"],)) for k in self._space}

    def _build_space(
        self, xx: torch.Tensor, yy: torch.Tensor
    ) -> dict[int, torch.Tensor]:
        fields = {}

        for lvl, c in self._coefs.items():
            e = retrieve_space_support(xx, yy, self._space[lvl], **self.specs)
            fields[lvl] = torch.einsum("c,cxy->xy", c, e.field)
        return fields
