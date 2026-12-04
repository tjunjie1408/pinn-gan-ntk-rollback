"""Analytical PDE references and NTK rollback helpers for arXiv:2605.15959v2."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Callable

import torch

UPSTREAM_REPO_URL = "https://github.com/realcrane/PINN-GAN"
UPSTREAM_PINNED_SHA = "081527f087b8228c4d2ebc8d17f5775f5f9911c6"

# Published Table 2 entries (validation MSE, training MSE) from arXiv:2605.15959v2, page 9.
# Upstream mapping note: Table 2 "Laplace" matches lap1_* configs / runs (lap2 is Appendix H.3.1 and the H.3.3 Laplace control).
TABLE2_PUBLISHED: dict[str, dict[str, object]] = {
    "pos": {
        "display_name": "Poisson",
        "niters": 3000,
        "yaml_grid_shape": (32, 32),
        "yaml_step_size": 10,
        "table5_grid_note": "32x32 (matches YAML)",
        "table5_step_note": "9 in Table 5 vs 10 in YAML",
        "lsgan_norb": (1.02e-8, 1.01e-8),
        "lsgan_rb": (5.86e-13, 5.84e-13),
        "gan_norb": (4.80e-7, 4.79e-7),
        "gan_rb": (8.43e-12, 8.47e-12),
    },
    "lap1": {
        "display_name": "Laplace",
        "niters": 3000,
        "yaml_grid_shape": (33, 33),
        "yaml_step_size": 10,
        "table5_grid_note": "32x32 intervals -> 33x33 linspace(0,1,nx+1)",
        "table5_step_note": "10 (matches YAML)",
        "lsgan_norb": (5.86e-10, 4.25e-10),
        "lsgan_rb": (3.49e-12, 2.74e-12),
        "gan_norb": (8.12e-6, 5.58e-6),
        "gan_rb": (2.39e-11, 1.69e-11),
    },
    "burv": {
        "display_name": "Viscous Burgers",
        "niters": 3300,
        "yaml_grid_shape": (65, 65),
        "yaml_step_size": 25,
        "table5_grid_note": "32x32 in Table 5 vs nx=64,nt=64 (65x65) in burv_ntk_*.yaml",
        "table5_step_note": "25 (matches YAML)",
        "lsgan_norb": (2.35e-2, 2.37e-2),
        "lsgan_rb": (4.34e-5, 3.49e-4),
        "gan_norb": (6.48e-4, 7.78e-4),
        "gan_rb": (2.57e-6, 3.87e-4),
    },
    "rea": {
        "display_name": "Reaction-Diffusion",
        "niters": 4500,
        "yaml_grid_shape": (33, 33),
        "yaml_step_size": 25,
        "table5_grid_note": "32x32 intervals -> 33x33 linspace(0,1,nx+1)",
        "table5_step_note": "10 in Table 5 vs 25 in rea_ntk_*.yaml",
        "lsgan_norb": (8.16e-7, 7.09e-7),
        "lsgan_rb": (1.18e-9, 9.24e-10),
        "gan_norb": (9.81e-8, 8.19e-8),
        "gan_rb": (1.40e-13, 1.08e-13),
    },
    "kle": {
        "display_name": "Klein-Gordon",
        "niters": 4000,
        "yaml_grid_shape": (33, 33),
        "yaml_step_size": 10,
        "table5_grid_note": "32x32 intervals -> 33x33 linspace(0,1,nx+1)",
        "table5_step_note": "10 (matches YAML)",
        "lsgan_norb": (3.91e-3, 3.23e-3),
        "lsgan_rb": (5.45e-5, 4.36e-5),
        "gan_norb": (1.65e-2, 1.40e-2),
        "gan_rb": (4.75e-10, 4.02e-10),
    },
}

UPSTREAM_RUN_DIRS: dict[tuple[str, str, str], str] = {
    ("pos", "gan", "rb"): "pos/Pos_NTK_gan_rb",
    ("pos", "gan", "norb"): "pos/Pos_NTK_none_1_1_gan",
    ("pos", "lsgan", "rb"): "pos/Pos_NTK_lsgan_rb",
    ("pos", "lsgan", "norb"): "pos/Pos_NTK_none_1_1_lsgan",
    ("lap1", "gan", "rb"): "lap1/Lap1_NTK_gan_rb",
    ("lap1", "gan", "norb"): "lap1/Lap1_NTK_none_1_1_gan",
    ("lap1", "lsgan", "rb"): "lap1/Lap1_NTK_lsgan_rb",
    ("lap1", "lsgan", "norb"): "lap1/Lap1_NTK_none_1_1_lsgan",
    ("burv", "gan", "rb"): "burv/Burv_NTK_gan_rb",
    ("burv", "gan", "norb"): "burv/Burv_NTK_none_1_1_gan",
    ("burv", "lsgan", "rb"): "burv/Burv_NTK_lsgan_rb",
    ("burv", "lsgan", "norb"): "burv/Burv_NTK_none_1_1_lsgan",
    ("rea", "gan", "rb"): "rea/Rea_NTK_gan_rb",
    ("rea", "gan", "norb"): "rea/Rea_NTK_none_1_1_gan",
    ("rea", "lsgan", "rb"): "rea/Rea_NTK_lsgan_rb",
    ("rea", "lsgan", "norb"): "rea/Rea_NTK_none_1_1_lsgan",
    ("kle", "gan", "rb"): "kle/Kle_NTK_gan_rb",
    ("kle", "gan", "norb"): "kle/Kle_NTK_none_1_1_gan",
    ("kle", "lsgan", "rb"): "kle/Kle_NTK_lsgan_rb",
    ("kle", "lsgan", "norb"): "kle/Kle_NTK_none_1_1_lsgan",
}


def diff(u: torch.Tensor, coord: torch.Tensor, order: int = 1) -> torch.Tensor:
    """Compute partial derivative of scalar tensor u with respect to coord."""
    if order < 1:
        raise ValueError(f"Derivative order must be >= 1, got {order}")
    der = torch.autograd.grad(
        u, coord, grad_outputs=torch.ones_like(u), create_graph=True
    )[0]
    for _ in range(1, order):
        der = torch.autograd.grad(
            der, coord, grad_outputs=torch.ones_like(der), create_graph=True
        )[0]
    return der


@dataclass(frozen=True)
class AnalyticalPDESpec:
    """Closed-form PDE benchmark definition with hard-BC lifting and operator."""

    key: str
    display_name: str
    domain: tuple[float, float, float, float]
    exact_solution: Callable[[torch.Tensor, torch.Tensor], torch.Tensor]
    hard_adjust: Callable[[torch.Tensor, torch.Tensor, torch.Tensor], torch.Tensor]
    pde_residual: Callable[[torch.Tensor, torch.Tensor, torch.Tensor], torch.Tensor]


def _poisson_exact(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    return x * (1.0 - x) * y * (1.0 - y) * torch.exp(x - y)


def _poisson_adjust(raw_u: torch.Tensor, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    return x * (1.0 - x) * y * (1.0 - y) * raw_u


def _poisson_residual(u: torch.Tensor, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    rhs = 2.0 * x * (y - 1.0) * (y - 2.0 * x + x * y + 2.0) * torch.exp(x - y)
    return diff(u, x, order=2) + diff(u, y, order=2) - rhs


def _laplace1_exact(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    pi = math.pi
    return (
        0.5
        / math.cosh(pi)
        * torch.sin(pi * x)
        * (torch.exp(pi * y) - torch.exp(-pi * y))
    )


def _laplace1_adjust(raw_u: torch.Tensor, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    pi = math.pi
    top_bc = 0.5 / math.cosh(pi) * torch.sin(pi * x) * (math.exp(pi) - math.exp(-pi))
    return y * top_bc + x * (1.0 - x) * y * (1.0 - y) * raw_u


def _laplace1_residual(u: torch.Tensor, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    return diff(u, x, order=2) + diff(u, y, order=2)


def _reaction_exact(x: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
    return (t / 5.0) * x * (1.0 - x)


def _reaction_adjust(raw_u: torch.Tensor, x: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
    return x * (1.0 - x) * (t / 5.0) * raw_u


def _reaction_residual(u: torch.Tensor, x: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
    return (
        diff(u, t, order=1)
        - diff(u, x, order=2)
        - 10.0 * u
        - 0.4 * t
        + (2.0 * t - 0.2) * x * (1.0 - x)
    )


def _klein_exact(x: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
    pi = math.pi
    return -0.2 * torch.sin(pi * x) * torch.cos(pi * t)


def _klein_adjust(raw_u: torch.Tensor, x: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
    pi = math.pi
    t_tilde = t / 2.0
    base = -0.2 * torch.sin(pi * x)
    return base + x * (1.0 - x) * (1.0 - torch.exp(-(t_tilde**2))) * raw_u


def _klein_residual(u: torch.Tensor, x: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
    pi = math.pi
    return (
        diff(u, t, order=2)
        - diff(u, x, order=2)
        - 4.0 * u
        - 0.8 * torch.sin(pi * x) * torch.cos(pi * t)
    )


ANALYTICAL_PDES: dict[str, AnalyticalPDESpec] = {
    "pos": AnalyticalPDESpec(
        key="pos",
        display_name="Poisson",
        domain=(0.0, 1.0, 0.0, 1.0),
        exact_solution=_poisson_exact,
        hard_adjust=_poisson_adjust,
        pde_residual=_poisson_residual,
    ),
    "lap1": AnalyticalPDESpec(
        key="lap1",
        display_name="Laplace",
        domain=(0.0, 1.0, 0.0, 1.0),
        exact_solution=_laplace1_exact,
        hard_adjust=_laplace1_adjust,
        pde_residual=_laplace1_residual,
    ),
    "rea": AnalyticalPDESpec(
        key="rea",
        display_name="Reaction-Diffusion",
        domain=(0.0, 1.0, 0.0, 5.0),
        exact_solution=_reaction_exact,
        hard_adjust=_reaction_adjust,
        pde_residual=_reaction_residual,
    ),
    "kle": AnalyticalPDESpec(
        key="kle",
        display_name="Klein-Gordon",
        domain=(0.0, 1.0, 0.0, 2.0),
        exact_solution=_klein_exact,
        hard_adjust=_klein_adjust,
        pde_residual=_klein_residual,
    ),
}


def compute_adversarial_gamma(
    residuals: torch.Tensor,
    discriminator: torch.nn.Module,
    method: str,
    eps: float = 1e-14,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Compute adversarial residual weights gamma matching NTK descent analysis."""
    method_norm = method.lower().strip()
    if method_norm not in ("gan", "lsgan", "wgan"):
        raise ValueError(f"Unsupported adversarial method {method!r}")

    r_in = residuals.detach().clone().requires_grad_(True)
    d_out = discriminator(r_in)
    d_grad = torch.autograd.grad(d_out.sum(), r_in, create_graph=False, retain_graph=False)[0]
    n_pts = r_in.numel()

    if method_norm == "wgan":
        gamma = (1.0 / n_pts) * d_grad
    elif method_norm == "gan":
        gamma = (1.0 / n_pts) * d_grad / (1.0 - d_out.detach() + eps)
    else:
        gamma = -(1.0 / n_pts) * d_grad * (d_out.detach() - 1.0)

    return gamma.detach(), d_out.detach(), d_grad.detach()


def compute_ntk_directional_score(
    generator: torch.nn.Module,
    residuals: torch.Tensor,
    gamma: torch.Tensor,
) -> torch.Tensor:
    """Matrix-free inner product s = <J_r^T r, J_r^T gamma> = r^T K_rr gamma."""
    params = [p for p in generator.parameters() if p.requires_grad]
    r_vec = residuals.reshape(-1)
    gamma_vec = gamma.reshape(-1)

    grads_r = torch.autograd.grad(
        torch.dot(r_vec, r_vec.detach()),
        params,
        retain_graph=True,
        create_graph=False,
        allow_unused=True,
    )
    grads_g = torch.autograd.grad(
        torch.dot(r_vec, gamma_vec.detach()),
        params,
        retain_graph=True,
        create_graph=False,
        allow_unused=True,
    )

    jt_r = torch.cat([g.reshape(-1) for g in grads_r if g is not None])
    jt_g = torch.cat([g.reshape(-1) for g in grads_g if g is not None])
    return torch.dot(jt_r, jt_g).detach()


def compute_explicit_ntk_score(
    generator: torch.nn.Module,
    residuals: torch.Tensor,
    gamma: torch.Tensor,
    retain_graph: bool = True,
) -> torch.Tensor:
    """Build explicit Jacobian J_r in R^{N x P} and return r^T (J_r J_r^T) gamma."""
    params = [p for p in generator.parameters() if p.requires_grad]
    r_vec = residuals.reshape(-1)
    rows = []
    for idx in range(r_vec.numel()):
        keep_graph = True if retain_graph else (idx + 1 < r_vec.numel())
        grads = torch.autograd.grad(
            r_vec[idx],
            params,
            retain_graph=keep_graph,
            create_graph=False,
            allow_unused=True,
        )
        rows.append(torch.cat([g.reshape(-1) for g in grads if g is not None]))
    jac = torch.stack(rows, dim=0)
    k_rr = jac @ jac.T
    return torch.dot(r_vec.detach(), k_rr @ gamma.reshape(-1).detach()).detach()


def select_generator_rollback(
    init_energy: float,
    step_energies: list[float],
    tol_g: float = 1e-12,
    rule: str = "upstream",
) -> tuple[int, int, float, bool]:
    """Simulate generator energy rollback acceptance across inner search steps.

    In upstream `denn/algos_NTK.py`, restoration executes only `if best_G_step > 1:`,
    so `best_G_step` in `{0, 1}` retains the final iterate instead of `best_state`.
    """
    best_energy = init_energy
    best_step = 0
    for idx, energy_val in enumerate(step_energies, start=1):
        if energy_val < best_energy - tol_g:
            best_energy = energy_val
            best_step = idx

    final_step = len(step_energies)
    final_energy = step_energies[-1] if step_energies else init_energy

    if rule == "upstream":
        restored = best_step > 1
    elif rule == "strict":
        restored = True
    else:
        raise ValueError(f"Unknown rollback rule {rule!r}")

    if restored:
        return best_step, best_step, best_energy, True
    return final_step, best_step, final_energy, False
