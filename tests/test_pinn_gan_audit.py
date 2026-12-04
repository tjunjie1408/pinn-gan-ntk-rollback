"""Offline unit and static-gate tests for 04-pinn-gan-ntk-rollback."""

from __future__ import annotations

import csv
import json
import math
import re
import sys
from decimal import Decimal
from pathlib import Path

import pytest
import torch
import torch.nn as nn

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = REPO_ROOT / "claims" / "pinn_gan_table2" / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from aggregate_sweep import (  # noqa: E402
    FORBIDDEN_LOG_RE,
    REGIME_ORDER,
    determine_overall_verdict,
    evaluate_paired_arm,
    summarize_positive_metric,
)
from audit_pinn_gan import _run_self_check  # noqa: E402
from checkpoint_runner import run_checkpointed_training  # noqa: E402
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


class _SyntheticPoissonProblem:
    """Minimal self-contained problem matching upstreamProblem API for offline tests."""

    def __init__(self, n: int = 5) -> None:
        xs = torch.linspace(0.1, 0.9, n, requires_grad=True)
        ys = torch.linspace(0.1, 0.9, n, requires_grad=True)
        gx, gy = torch.meshgrid(xs, ys, indexing="ij")
        self.gx, self.gy = gx.reshape(-1, 1), gy.reshape(-1, 1)
        self.spec = ANALYTICAL_PDES["pos"]

    def get_grid(self) -> tuple[torch.Tensor, torch.Tensor]:
        return self.gx, self.gy

    def get_grid_sample(
        self, _g: torch.Tensor, _r: torch.Tensor, _rd: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        return (
            self.gx + 0.01 * torch.randn_like(self.gx),
            self.gy + 0.01 * torch.randn_like(self.gy),
        )

    def get_solution(self, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        return self.spec.exact_solution(x, y)

    def adjust(self, u: torch.Tensor, x: torch.Tensor, y: torch.Tensor) -> dict[str, torch.Tensor]:
        return {"pred": self.spec.hard_adjust(u, x, y)}

    def get_equation(self, u: torch.Tensor, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        return self.spec.pde_residual(self.spec.hard_adjust(u, x, y), x, y)


def _make_tiny_pair(seed: int) -> tuple[nn.Module, nn.Module]:
    torch.manual_seed(seed)
    gen = nn.Sequential(nn.Linear(2, 8), nn.Tanh(), nn.Linear(8, 1))
    disc = nn.Sequential(nn.Linear(1, 6), nn.Tanh(), nn.Linear(6, 1), nn.Sigmoid())
    return gen, disc


def test_checkpoint_runner_exact_resume_parity_and_strict_rule(tmp_path: Path) -> None:
    import numpy as np

    prob_full = _SyntheticPoissonProblem()
    g_full, d_full = _make_tiny_pair(7)
    torch.manual_seed(7)
    np.random.seed(7)
    res_full = run_checkpointed_training(
        g_full,
        d_full,
        prob_full,
        niters=6,
        g_lr=1e-3,
        g_betas=(0.9, 0.999),
        d_lr=1e-3,
        d_betas=(0.9, 0.999),
        gamma=0.95,
        step_size=2,
        noise=True,
        G_iters=4,
        D_iters=4,
        wgan=False,
        gan=True,
        lsgan=False,
        g_rollback_rule="upstream",
        dirname=tmp_path / "full",
        checkpoint_every=3,
        resume=False,
    )
    assert res_full["status"] == "complete"

    prob_part = _SyntheticPoissonProblem()
    g_part, d_part = _make_tiny_pair(7)
    torch.manual_seed(7)
    np.random.seed(7)
    res_chunk1 = run_checkpointed_training(
        g_part,
        d_part,
        prob_part,
        niters=6,
        g_lr=1e-3,
        g_betas=(0.9, 0.999),
        d_lr=1e-3,
        d_betas=(0.9, 0.999),
        gamma=0.95,
        step_size=2,
        noise=True,
        G_iters=4,
        D_iters=4,
        wgan=False,
        gan=True,
        lsgan=False,
        g_rollback_rule="upstream",
        dirname=tmp_path / "resumed",
        checkpoint_every=3,
        resume=False,
        stop_after_epoch=3,
    )
    assert res_chunk1["status"] == "partial"
    assert res_chunk1["completed_epochs"] == 3

    prob_res = _SyntheticPoissonProblem()
    g_res, d_res = _make_tiny_pair(999)
    res_chunk2 = run_checkpointed_training(
        g_res,
        d_res,
        prob_res,
        niters=6,
        g_lr=1e-3,
        g_betas=(0.9, 0.999),
        d_lr=1e-3,
        d_betas=(0.9, 0.999),
        gamma=0.95,
        step_size=2,
        noise=True,
        G_iters=4,
        D_iters=4,
        wgan=False,
        gan=True,
        lsgan=False,
        g_rollback_rule="upstream",
        dirname=tmp_path / "resumed",
        checkpoint_every=3,
        resume=True,
    )
    assert res_chunk2["status"] == "complete"

    for k, v in g_full.state_dict().items():
        assert torch.max(torch.abs(v - g_res.state_dict()[k])).item() == 0.0
    for k, v in d_full.state_dict().items():
        assert torch.max(torch.abs(v - d_res.state_dict()[k])).item() == 0.0
    assert res_full["mses"]["val"] == res_chunk2["mses"]["val"]
    assert res_full["losses"]["best_G_step"] == res_chunk2["losses"]["best_G_step"]
    assert res_full["losses"]["best_D_step"] == res_chunk2["losses"]["best_D_step"]
    assert res_full["losses"]["rKr_gamma"] == res_chunk2["losses"]["rKr_gamma"]

    # Also verify strict rule runs cleanly and restores even at epoch best_G_step <= 1.
    prob_strict = _SyntheticPoissonProblem()
    g_strict, d_strict = _make_tiny_pair(7)
    torch.manual_seed(7)
    np.random.seed(7)
    res_strict = run_checkpointed_training(
        g_strict,
        d_strict,
        prob_strict,
        niters=3,
        g_lr=5e-2,
        g_betas=(0.9, 0.999),
        d_lr=1e-3,
        d_betas=(0.9, 0.999),
        gamma=0.95,
        step_size=2,
        noise=True,
        G_iters=4,
        D_iters=4,
        wgan=False,
        gan=True,
        lsgan=False,
        g_rollback_rule="strict",
        dirname=tmp_path / "strict",
        checkpoint_every=3,
        resume=False,
    )
    assert res_strict["status"] == "complete"
    assert len(res_strict["losses"]["residual_energy"]) == 3


def test_billing_summary_reconciles_app_costs() -> None:
    path = SRC_DIR.parent / "logs" / "billing_summary.json"
    billing = json.loads(path.read_text(encoding="utf-8"))
    apps = billing["apps"]
    assert len({app["app_id"] for app in apps}) == len(apps) == 6
    assert sum(Decimal(app["cost_usd"]) for app in apps) == Decimal(billing["total_usd"])
    assert Decimal(billing["total_usd"]) == Decimal("60.26563195")
    c1_costs = [Decimal(app["cost_usd"]) for app in apps if app["stage"].startswith("c1_")]
    assert len(c1_costs) == 3
    assert sum(c1_costs) == Decimal(billing["c1_subtotal_usd"]) == Decimal("34.25516004")


def test_results_quantities_declare_tolerances() -> None:
    path = SRC_DIR.parent / "results.json"
    quantities = json.loads(path.read_text(encoding="utf-8"))["quantities"]
    assert len(quantities) == 8
    for quantity in quantities:
        tolerance = quantity["tolerance"]
        assert set(tolerance) in ({"abs"}, {"rel"})
        amount, = tolerance.values()
        assert type(amount) in (int, float) and math.isfinite(amount) and amount > 0


def test_results_json_matches_committed_csvs() -> None:
    results_path = REPO_ROOT / "claims" / "pinn_gan_table2" / "results.json"
    results = json.loads(results_path.read_text(encoding="utf-8"))

    assert results["schema"] == "neurips26-repro/results/v1"
    assert results["verdict"] == "inconclusive"
    assert results["scale"] == "reduced"
    assert results["n_fits"] == 24
    assert results["problems_tested"] == ["lap1", "kle"]
    assert results["problems_unrun"] == ["pos", "burv", "rea"]
    assert results["seeds"] == [0, 1, 2]
    assert len(results["fits"]) == 24

    per_fit_path = REPO_ROOT / "figures" / "pinn_gan_table2_per_fit.csv"
    with per_fit_path.open(newline="", encoding="utf-8") as handle:
        per_fit_rows = list(csv.DictReader(handle))
    assert len(per_fit_rows) == 24

    by_unit = {row["unit"]: row for row in per_fit_rows}
    for fit in results["fits"]:
        row = by_unit[fit["unit"]]
        assert math.isclose(float(row["val_solution_mse"]), fit["val_solution_mse"], rel_tol=1e-12)
        assert math.isclose(float(row["val_residual_mse"]), fit["val_residual_mse"], rel_tol=1e-12)
        assert math.isclose(float(row["elapsed_s"]), fit["elapsed_s"], rel_tol=1e-12)
        assert math.isfinite(fit["val_solution_mse"])
        assert math.isfinite(fit["dense_solution_mse"])

    summary_path = REPO_ROOT / "figures" / "pinn_gan_table2_summary.csv"
    with summary_path.open(newline="", encoding="utf-8") as handle:
        summary_rows = list(csv.DictReader(handle))
    assert len(summary_rows) == 8
    for row in summary_rows:
        arm_key = f"{row['problem']}_{row['method']}_{row['rollback']}"
        arm_info = results["arm_summaries"][arm_key]
        assert math.isclose(
            float(row["val_mse_geom_mean"]), arm_info["val_solution_mse"]["geom_mean"], rel_tol=1e-12
        )
        pair_key = f"{row['problem']}_{row['method']}"
        assert row["arm_verdict"] == results["paired_comparisons"][pair_key]["arm_verdict"]

    traj_path = REPO_ROOT / "figures" / "pinn_gan_training_trajectories.csv"
    with traj_path.open(newline="", encoding="utf-8") as handle:
        traj_rows = list(csv.DictReader(handle))
    # 12 lap1 fits * 121 samples + 12 kle fits * 161 samples = 3,384 rows.
    assert len(traj_rows) == 12 * 121 + 12 * 161


def test_figures_csv_and_logs_hygiene() -> None:
    targets = [
        REPO_ROOT / "claims" / "pinn_gan_table2" / "results.json",
        REPO_ROOT / "claims" / "pinn_gan_table2" / "logs" / "sweep-complete.json",
        REPO_ROOT / "claims" / "pinn_gan_table2" / "logs" / "per_fit_audit_summary.jsonl",
        *sorted((REPO_ROOT / "figures").glob("*.csv")),
    ]
    for path in targets:
        raw = path.read_bytes()
        assert b"\r" not in raw, f"CRLF detected in {path}"
        text = raw.decode("utf-8")
        assert not FORBIDDEN_LOG_RE.search(text), f"Forbidden path/volume token in {path}"


def test_verdict_and_paired_arm_logic() -> None:
    stats = summarize_positive_metric([1.0, 10.0, 100.0])
    assert math.isclose(float(stats["geom_mean"]), 10.0, rel_tol=1e-12)

    passing = evaluate_paired_arm([1e-3, 1e-2, 5e-3], [1e-6, 2e-6, 3e-6])
    assert passing["arm_verdict"] == "pass_within_confounded_budget"
    assert passing["rb_beats_norb_count"] == 3
    assert passing["seed_spread_non_overlapping"] is True

    unstable = evaluate_paired_arm([4e-3, 2e-2, 1.5e-3], [1.7e-4, 2.4e-3, 3.9e-3])
    assert unstable["arm_verdict"] == "fail_multi_seed_stability"
    assert unstable["rb_beats_norb_count"] == 2
    assert unstable["seed_spread_non_overlapping"] is False

    assert (
        determine_overall_verdict(
            {"lap1_lsgan": "pass_within_confounded_budget", "kle_lsgan": "fail_multi_seed_stability"},
            scale="reduced",
            ablation_mode="upstream",
        )[0]
        == "inconclusive"
    )
    assert (
        determine_overall_verdict(
            {"pos_gan": "pass_within_confounded_budget", "lap1_gan": "pass_within_confounded_budget"},
            scale="full",
            ablation_mode="matched_20_20_norb",
        )[0]
        == "verified"
    )
    assert (
        determine_overall_verdict(
            {"lap1_gan": "fail_no_improvement", "kle_gan": "fail_no_improvement"},
            scale="reduced",
            ablation_mode="upstream",
        )[0]
        == "refuted"
    )


def test_causal_ablation_csvs_and_logs() -> None:
    per_fit_path = REPO_ROOT / "figures" / "pinn_gan_causal_ablation_per_fit.csv"
    summary_path = REPO_ROOT / "figures" / "pinn_gan_causal_ablation_summary.csv"
    traj_path = REPO_ROOT / "figures" / "pinn_gan_causal_ablation_trajectories.csv"
    ab_jsonl = REPO_ROOT / "claims" / "pinn_gan_table2" / "logs" / "ablation_per_fit_audit_summary.jsonl"
    ab_completes = [
        REPO_ROOT / "claims" / "pinn_gan_table2" / "logs" / "ablation-20x20-complete.json",
        REPO_ROOT / "claims" / "pinn_gan_table2" / "logs" / "ablation-strict-kle-lsgan-complete.json",
        REPO_ROOT / "claims" / "pinn_gan_table2" / "logs" / "ablation-strict-lap1-gan-complete.json",
    ]

    for path in (per_fit_path, summary_path, traj_path, ab_jsonl, *ab_completes):
        raw = path.read_bytes()
        assert b"\r" not in raw, f"CRLF detected in {path}"
        text = raw.decode("utf-8")
        assert not FORBIDDEN_LOG_RE.search(text), f"Forbidden path/volume token in {path}"

    with per_fit_path.open(newline="", encoding="utf-8") as handle:
        per_fit = list(csv.DictReader(handle))
    assert len(per_fit) == 42

    regime_counts: dict[str, int] = {}
    grouped: dict[tuple[str, str, str], list[float]] = {}
    for row in per_fit:
        reg = row["regime"]
        assert reg in REGIME_ORDER
        regime_counts[reg] = regime_counts.get(reg, 0) + 1
        val = float(row["val_solution_mse"])
        assert math.isfinite(val) and val > 0.0
        assert math.isfinite(float(row["val_residual_mse"]))
        assert math.isfinite(float(row["dense_solution_mse"]))
        grouped.setdefault((row["problem"], row["method"], reg), []).append(val)

    assert regime_counts == {
        "norb_1x1": 12,
        "norb_20x20": 12,
        "rb_upstream": 12,
        "rb_strict": 6,
    }

    with summary_path.open(newline="", encoding="utf-8") as handle:
        summary = list(csv.DictReader(handle))
    assert len(summary) == 14

    geom_by_group = {k: float(summarize_positive_metric(v)["geom_mean"]) for k, v in grouped.items()}
    for srow in summary:
        key = (srow["problem"], srow["method"], srow["regime"])
        gm = geom_by_group[key]
        assert math.isclose(float(srow["val_mse_geom_mean"]), gm, rel_tol=1e-12)
        gm_1x1 = geom_by_group[(srow["problem"], srow["method"], "norb_1x1")]
        gm_20x20 = geom_by_group[(srow["problem"], srow["method"], "norb_20x20")]
        assert math.isclose(float(srow["geom_ratio_vs_norb_1x1"]), gm_1x1 / gm, rel_tol=1e-12)
        assert math.isclose(float(srow["geom_ratio_vs_norb_20x20"]), gm_20x20 / gm, rel_tol=1e-12)

    with traj_path.open(newline="", encoding="utf-8") as handle:
        traj = list(csv.DictReader(handle))
    # 9 lap1 fits * 121 samples + 9 kle fits * 161 samples = 2,538 rows.
    assert len(traj) == 9 * 121 + 9 * 161
    for trow in traj:
        assert math.isfinite(float(trow["val_mse"]))
        assert math.isfinite(float(trow["residual_energy"]))
