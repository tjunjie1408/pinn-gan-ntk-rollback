"""Offline unit and static-gate tests for 04-pinn-gan-ntk-rollback."""

from __future__ import annotations

import math
import re
import sys
from pathlib import Path

import pytest
import torch
import torch.nn as nn

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = REPO_ROOT / "claims" / "pinn_gan_table2" / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from audit_pinn_gan import _run_self_check  # noqa: E402
from pde_reference import (  # noqa: E402
    ANALYTICAL_PDES,
    TABLE2_PUBLISHED,
    compute_adversarial_gamma,
    compute_explicit_ntk_score,
    compute_ntk_directional_score,
    select_generator_rollback,
)


@pytest.mark.parametrize("pde_key", ["pos", "lap1", "rea", "kle"])
def test_analytical_pdes_zero_residual_and_hard_bc(pde_key: str) -> None:
    spec = ANALYTICAL_PDES[pde_key]
    xmin, xmax, ymin, ymax = spec.domain
    xs = torch.linspace(xmin, xmax, 15, dtype=torch.float64, requires_grad=True)
    ys = torch.linspace(ymin, ymax, 15, dtype=torch.float64, requires_grad=True)
    gx, gy = torch.meshgrid(xs, ys, indexing="ij")
    xf, yf = gx.reshape(-1, 1), gy.reshape(-1, 1)

    u_exact = spec.exact_solution(xf, yf)
    resid = spec.pde_residual(u_exact, xf, yf)
    assert torch.max(torch.abs(resid)).item() < 1e-11

    raw_pert = torch.ones_like(xf) * 3.7
    lifted = spec.hard_adjust(raw_pert, xf, yf)
    on_x_bc = (xf <= xmin + 1e-12) | (xf >= xmax - 1e-12)
    if pde_key in ("rea", "kle"):
        on_bc = on_x_bc | (yf <= ymin + 1e-12)
    else:
        on_bc = on_x_bc | (yf <= ymin + 1e-12) | (yf >= ymax - 1e-12)
    assert torch.max(torch.abs(lifted[on_bc] - u_exact[on_bc])).item() < 1e-12


@pytest.mark.parametrize("method", ["gan", "lsgan", "wgan"])
def test_matrix_free_ntk_matches_explicit_jacobian_and_gamma_fd(method: str) -> None:
    torch.manual_seed(42)
    dtype = torch.float64
    gen = nn.Sequential(nn.Linear(2, 12, dtype=dtype), nn.Tanh(), nn.Linear(12, 1, dtype=dtype))
    if method == "gan":
        disc = nn.Sequential(
            nn.Linear(1, 6, dtype=dtype), nn.Tanh(), nn.Linear(6, 1, dtype=dtype), nn.Sigmoid()
        )
    else:
        disc = nn.Sequential(nn.Linear(1, 6, dtype=dtype), nn.Tanh(), nn.Linear(6, 1, dtype=dtype))

    x_pts = torch.linspace(0.15, 0.85, 5, dtype=dtype, requires_grad=True).reshape(-1, 1)
    y_pts = torch.linspace(0.2, 0.8, 5, dtype=dtype, requires_grad=True).reshape(-1, 1)
    spec = ANALYTICAL_PDES["pos"]
    u_adj = spec.hard_adjust(gen(torch.cat((x_pts, y_pts), dim=1)), x_pts, y_pts)
    resid = spec.pde_residual(u_adj, x_pts, y_pts)

    gamma, d_out, d_grad = compute_adversarial_gamma(resid, disc, method=method)

    # Central finite difference check on scalar D'(r)
    h = 1e-6
    with torch.no_grad():
        r_det = resid.detach()
        d_plus = disc(r_det + h)
        d_minus = disc(r_det - h)
        fd_grad = (d_plus - d_minus) / (2.0 * h)
    assert torch.max(torch.abs(d_grad - fd_grad)).item() < 1e-8
    assert d_out.shape == resid.shape

    s_free = compute_ntk_directional_score(gen, resid, gamma)
    s_expl = compute_explicit_ntk_score(gen, resid, gamma)
    assert torch.abs(s_free - s_expl).item() < 1e-11


def test_rollback_selector_upstream_off_by_one_witness() -> None:
    # best_G_step == 0: energy worsened on all steps -> upstream keeps final step instead of 0!
    step, best, energy, restored = select_generator_rollback(1.0, [2.0, 3.0], rule="upstream")
    assert (step, best, energy, restored) == (2, 0, 3.0, False)
    assert select_generator_rollback(1.0, [2.0, 3.0], rule="strict") == (0, 0, 1.0, True)

    # best_G_step == 1: step 1 improved, step 2 worsened -> upstream STILL fails to restore step 1!
    step1, best1, energy1, restored1 = select_generator_rollback(1.0, [0.3, 4.0], rule="upstream")
    assert (step1, best1, energy1, restored1) == (2, 1, 4.0, False)
    assert select_generator_rollback(1.0, [0.3, 4.0], rule="strict") == (1, 1, 0.3, True)

    # best_G_step >= 2: upstream restores best_G_state
    step2, best2, energy2, restored2 = select_generator_rollback(1.0, [0.8, 0.25, 1.9], rule="upstream")
    assert (step2, best2, energy2, restored2) == (2, 2, 0.25, True)


def test_table2_published_targets_and_self_check_entrypoint() -> None:
    assert set(TABLE2_PUBLISHED.keys()) == {"pos", "lap1", "burv", "rea", "kle"}
    for entry in TABLE2_PUBLISHED.values():
        assert math.isfinite(entry["lsgan_rb"][0])  # type: ignore[index]
        assert entry["lsgan_rb"][0] < entry["lsgan_norb"][0]  # type: ignore[index]
        assert entry["gan_rb"][0] < entry["gan_norb"][0]  # type: ignore[index]
    assert _run_self_check() == 0


def test_static_gates_on_claim_scripts() -> None:
    run_sh = REPO_ROOT / "claims" / "pinn_gan_table2" / "run.sh"
    fetch_sh = REPO_ROOT / "data" / "fetch.sh"
    for sh in (run_sh, fetch_sh):
        raw = sh.read_bytes()
        assert b"\r" not in raw, f"CRLF detected in {sh}"

    forbidden = (
        r"\bcurl\b",
        r"\bwget\b",
        r"\bpip3? install\b",
        r"\bgit clone\b",
        r"snapshot_download\(",
        r"hf_hub_download\(",
        r"load_dataset\(",
    )
    for script in [run_sh, *sorted(SRC_DIR.glob("*.py"))]:
        text = script.read_text(encoding="utf-8")
        assert "../" not in text, f"Forbidden '../' in {script}"
        for pat in forbidden:
            assert not re.search(pat, text), f"Forbidden network pattern {pat} in {script}"
