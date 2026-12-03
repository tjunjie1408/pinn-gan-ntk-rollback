"""Offline-safe reproduction and audit harness for arXiv:2605.15959v2 (Table 2)."""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn

from aggregate_sweep import aggregate_ablation, aggregate_sweep, parse_billing_json
from checkpoint_runner import run_checkpointed_training
from pde_reference import (
    ANALYTICAL_PDES,
    TABLE2_PUBLISHED,
    UPSTREAM_PINNED_SHA,
    UPSTREAM_RUN_DIRS,
    compute_adversarial_gamma,
    compute_explicit_ntk_score,
    compute_ntk_directional_score,
    select_generator_rollback,
)

ALL_PROBLEMS = ("pos", "lap1", "burv", "rea", "kle")
CLAIM_METHODS = ("gan", "lsgan")
ROLLBACK_ARMS = ("rb", "norb")


def _emit(event: str, **payload: Any) -> None:
    record = {"event": event, **payload}
    print(json.dumps(record, allow_nan=False), flush=True)


def _peak_host_rss_bytes() -> int | None:
    try:
        import resource

        usage = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        if sys.platform == "darwin":
            return int(usage)
        return int(usage) * 1024
    except Exception:
        return None


def _upstream_root() -> Path:
    return Path.cwd() / "data" / "upstream" / "PINN-GAN"


def _verify_upstream_checkout(root: Path) -> str:
    if not root.is_dir():
        raise FileNotFoundError(
            f"Pinned upstream checkout not found at {root}. Run data/fetch.sh first."
        )
    rev = subprocess.check_output(
        ["git", "-C", str(root), "rev-parse", "HEAD"], text=True
    ).strip()
    if rev != UPSTREAM_PINNED_SHA:
        raise RuntimeError(
            f"Upstream HEAD mismatch at {root}: expected {UPSTREAM_PINNED_SHA}, got {rev}"
        )
    return rev


def _run_self_check() -> int:
    dtype = torch.float64
    device = torch.device("cpu")
    pde_checks: dict[str, dict[str, float]] = {}

    for key, spec in ANALYTICAL_PDES.items():
        xmin, xmax, ymin, ymax = spec.domain
        xs = torch.linspace(xmin, xmax, 17, dtype=dtype, device=device, requires_grad=True)
        ys = torch.linspace(ymin, ymax, 17, dtype=dtype, device=device, requires_grad=True)
        gx, gy = torch.meshgrid(xs, ys, indexing="ij")
        xf, yf = gx.reshape(-1, 1), gy.reshape(-1, 1)

        u_exact = spec.exact_solution(xf, yf)
        resid_exact = spec.pde_residual(u_exact, xf, yf)

        # Boundary agreement test with nonzero raw perturbation
        raw_one = torch.ones_like(xf)
        lifted = spec.hard_adjust(raw_one, xf, yf)
        on_x_boundary = (xf <= xmin + 1e-12) | (xf >= xmax - 1e-12)
        if key == "kle":
            on_bc = on_x_boundary | (yf <= ymin + 1e-12)
        elif key == "rea":
            on_bc = on_x_boundary | (yf <= ymin + 1e-12)
        else:
            on_bc = on_x_boundary | (yf <= ymin + 1e-12) | (yf >= ymax - 1e-12)

        bc_err = float(torch.max(torch.abs(lifted[on_bc] - u_exact[on_bc])).item())
        resid_max = float(torch.max(torch.abs(resid_exact)).item())
        if resid_max >= 1e-11 or bc_err >= 1e-12:
            raise AssertionError(
                f"Analytical check failed for {key}: resid_max={resid_max}, bc_err={bc_err}"
            )
        pde_checks[key] = {"max_abs_residual": resid_max, "max_bc_error": bc_err}

    # Matrix-free vs explicit NTK inner-product check in float64
    torch.manual_seed(0)
    gen = nn.Sequential(nn.Linear(2, 16, dtype=dtype), nn.Tanh(), nn.Linear(16, 1, dtype=dtype))
    disc_gan = nn.Sequential(nn.Linear(1, 8, dtype=dtype), nn.Tanh(), nn.Linear(8, 1, dtype=dtype), nn.Sigmoid())
    disc_lsgan = nn.Sequential(nn.Linear(1, 8, dtype=dtype), nn.Tanh(), nn.Linear(8, 1, dtype=dtype))

    x_pts = torch.linspace(0.1, 0.9, 6, dtype=dtype, requires_grad=True).reshape(-1, 1)
    y_pts = torch.linspace(0.1, 0.9, 6, dtype=dtype, requires_grad=True).reshape(-1, 1)
    pts = torch.cat((x_pts, y_pts), dim=1)
    spec_pos = ANALYTICAL_PDES["pos"]

    ntk_diffs: dict[str, float] = {}
    for m_name, disc in (("gan", disc_gan), ("lsgan", disc_lsgan)):
        r_vec = spec_pos.pde_residual(spec_pos.hard_adjust(gen(pts), x_pts, y_pts), x_pts, y_pts)
        gamma_vec, _, _ = compute_adversarial_gamma(r_vec, disc, method=m_name)
        s_free = compute_ntk_directional_score(gen, r_vec, gamma_vec)
        s_expl = compute_explicit_ntk_score(gen, r_vec, gamma_vec)
        delta = float(torch.abs(s_free - s_expl).item())
        if delta >= 1e-11:
            raise AssertionError(f"NTK parity failed for {m_name}: |free - explicit|={delta}")
        ntk_diffs[m_name] = delta

    # Rollback witness checks
    w0 = select_generator_rollback(1.0, [2.0, 3.0], rule="upstream")
    w1 = select_generator_rollback(1.0, [0.4, 2.5], rule="upstream")
    w2 = select_generator_rollback(1.0, [0.9, 0.2, 1.5], rule="upstream")
    assert w0 == (2, 0, 3.0, False)
    assert w1 == (2, 1, 2.5, False)
    assert w2 == (2, 2, 0.2, True)

    _emit(
        "self_check_complete",
        passed=True,
        upstream_pinned_sha=UPSTREAM_PINNED_SHA,
        analytical_pdes=pde_checks,
        ntk_score_parity=ntk_diffs,
        rollback_witness={
            "best_step_0_kept_final": not w0[3],
            "best_step_1_kept_final": not w1[3],
            "best_step_2_restored_best": w2[3],
        },
    )
    return 0


def _run_audit_upstream_curves() -> int:
    root = _upstream_root()
    rev = _verify_upstream_checkout(root)
    runs_dir = root / "experiments_plot" / "runs"

    checked = 0
    mismatches = 0
    for problem in ALL_PROBLEMS:
        t2 = TABLE2_PUBLISHED[problem]
        expected_len = int(t2["niters"])  # type: ignore[arg-type]
        for method in CLAIM_METHODS:
            for rb in ROLLBACK_ARMS:
                rel_dir = UPSTREAM_RUN_DIRS[(problem, method, rb)]
                run_dir = runs_dir / rel_dir
                val_arr = np.load(run_dir / "val_mse.npy")
                train_path = run_dir / "train_mse.npy"
                train_arr = np.load(train_path) if train_path.is_file() else None
                pub_val, pub_train = t2[f"{method}_{rb}"]  # type: ignore[misc]

                final_val = float(val_arr[-1])
                final_train = float(train_arr[-1]) if train_arr is not None else None
                rel_diff = abs(final_val - pub_val) / max(pub_val, 1e-30)
                if len(val_arr) != expected_len or rel_diff > 0.02:
                    mismatches += 1
                checked += 1
                _emit(
                    "upstream_curve_checked",
                    problem=problem,
                    method=method,
                    rollback=rb,
                    epochs=len(val_arr),
                    expected_epochs=expected_len,
                    final_val_mse=final_val,
                    published_val_mse=pub_val,
                    rel_diff_val=rel_diff,
                    final_train_mse=final_train,
                    published_train_mse=pub_train,
                )

    _emit(
        "audit_upstream_curves_complete",
        upstream_sha=rev,
        checked=checked,
        mismatches=mismatches,
        passed=(mismatches == 0 and checked == 20),
    )
    return 0 if mismatches == 0 and checked == 20 else 1


def _summarize_trace(losses: dict[str, list[Any]]) -> dict[str, Any]:
    g_steps = [int(v) for v in losses.get("best_G_step", [])]
    d_steps = [int(v) for v in losses.get("best_D_step", [])]
    scores = [float(v) for v in losses.get("rKr_gamma", [])]
    pos_scores = [s for s in scores if s > 0.0]

    def _stats(vals: list[int]) -> dict[str, float | int]:
        if not vals:
            return {"count": 0, "mean": 0.0, "max": 0}
        return {
            "count": len(vals),
            "eq_0": sum(1 for v in vals if v == 0),
            "eq_1": sum(1 for v in vals if v == 1),
            "ge_2": sum(1 for v in vals if v >= 2),
            "mean": float(sum(vals) / len(vals)),
            "max": int(max(vals)),
        }

    return {
        "best_G_step": _stats(g_steps),
        "best_D_step": _stats(d_steps),
        "rKr_gamma_positive_ratio": float(len(pos_scores) / len(scores)) if scores else 0.0,
        "rKr_gamma_positive_mean": float(sum(pos_scores) / len(pos_scores)) if pos_scores else 0.0,
        "rKr_gamma_max": float(max(scores)) if scores else 0.0,
    }


def _evaluate_independent(
    gen: torch.nn.Module,
    problem_obj: Any,
    problem_key: str,
    device: torch.device,
) -> dict[str, Any]:
    """Evaluate exact-solution MSE and PDE-residual MSE separately."""
    torch.set_default_device("cpu")
    gen.eval()

    x_val, y_val = problem_obj.get_grid()
    x_val = x_val.detach().clone().to(device=device).requires_grad_(True)
    y_val = y_val.detach().clone().to(device=device).requires_grad_(True)
    grid_val = torch.cat((x_val, y_val), dim=1)

    raw_val = gen(grid_val)
    pred_val = problem_obj.adjust(raw_val, x_val, y_val)["pred"]
    sol_val = problem_obj.get_solution(x_val, y_val).to(device=device, dtype=pred_val.dtype)
    resid_val = problem_obj.get_equation(raw_val, x_val, y_val)

    err_val = (pred_val - sol_val).detach()
    sol_norm = float(torch.linalg.vector_norm(sol_val.detach()).item())
    err_norm = float(torch.linalg.vector_norm(err_val).item())
    resid_det = resid_val.detach().reshape(-1)

    metrics: dict[str, Any] = {
        "val_n_points": int(pred_val.numel()),
        "val_solution_mse": float(torch.mean(err_val**2).item()),
        "val_solution_rel_l2": float(err_norm / max(sol_norm, 1e-30)),
        "val_solution_max_abs": float(torch.max(torch.abs(err_val)).item()),
        "val_residual_mse": float(torch.mean(resid_det**2).item()),
        "val_residual_l2": float(torch.linalg.vector_norm(resid_det).item()),
        "val_residual_energy": float(0.5 * torch.sum(resid_det**2).item()),
        "val_residual_max_abs": float(torch.max(torch.abs(resid_det)).item()),
    }

    if problem_key in ANALYTICAL_PDES:
        spec = ANALYTICAL_PDES[problem_key]
        xmin, xmax, ymin, ymax = spec.domain
        n_dense = 65
        dx = (xmax - xmin) / (n_dense + 1)
        dy = (ymax - ymin) / (n_dense + 1)
        xs = torch.linspace(xmin + dx, xmax - dx, n_dense, device=device, requires_grad=True)
        ys = torch.linspace(ymin + dy, ymax - dy, n_dense, device=device, requires_grad=True)
        gx, gy = torch.meshgrid(xs, ys, indexing="ij")
        xd, yd = gx.reshape(-1, 1), gy.reshape(-1, 1)
        raw_d = gen(torch.cat((xd, yd), dim=1))
        u_d = spec.hard_adjust(raw_d, xd, yd)
        u_ex = spec.exact_solution(xd, yd)
        r_d = spec.pde_residual(u_d, xd, yd).detach().reshape(-1)
        e_d = (u_d - u_ex).detach().reshape(-1)
        metrics["dense_interior"] = {
            "grid": f"{n_dense}x{n_dense}",
            "solution_mse": float(torch.mean(e_d**2).item()),
            "solution_max_abs": float(torch.max(torch.abs(e_d)).item()),
            "residual_mse": float(torch.mean(r_d**2).item()),
            "residual_max_abs": float(torch.max(torch.abs(r_d)).item()),
        }

    return metrics


def _write_json_atomic(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".json.tmp")
    try:
        tmp.write_text(json.dumps(payload, indent=2, allow_nan=False) + "\n", encoding="utf-8")
        os.replace(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)


def _configure_training_params(
    params: dict[str, Any],
    *,
    rollback: str,
    ablation_mode: str,
    seed: int,
    niters: int | None,
    out_dir: Path,
) -> dict[str, Any]:
    train_cfg = params["training"]
    if rollback == "norb":
        if ablation_mode == "matched_20_20_norb":
            train_cfg.update(
                {
                    "G_iters": 20,
                    "D_iters": 20,
                    "ntk": False,
                    "energy": False,
                }
            )
        else:
            train_cfg.update(
                {
                    "G_iters": 1,
                    "D_iters": 1,
                    "adaptive_G": False,
                    "adaptive_D": False,
                    "ntk": False,
                    "energy": False,
                }
            )

    if niters is not None:
        train_cfg["niters"] = int(niters)

    train_cfg["modelseed"] = int(seed)
    train_cfg["seed"] = int(seed)
    train_cfg["plot"] = False
    train_cfg["save"] = True
    train_cfg["log"] = False
    train_cfg["save_for_animation"] = False
    train_cfg["dirname"] = str(out_dir.resolve())
    return train_cfg


def _run_fit(args: argparse.Namespace) -> int:
    root = _upstream_root()
    rev = _verify_upstream_checkout(root)
    if str(root) not in sys.path:
        sys.path.insert(0, str(root))

    import denn.experiments as upstream_exp
    from denn.algos_NTK import compute_gamma, compute_rKr_gamma
    from denn.algos_NTK import train_GAN_2D as train_ntk
    from denn.config.config import get_config, write_config
    from denn.utils import calc_gradient_penalty, save_training_arrays

    pkey = f"{args.problem}_ntk_{args.method}"
    params = get_config(pkey)
    out_dir = Path(args.output_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    train_cfg = _configure_training_params(
        params,
        rollback=args.rollback,
        ablation_mode=args.ablation_mode,
        seed=int(args.seed),
        niters=args.niters,
        out_dir=out_dir,
    )

    resolved_device = upstream_exp.resolve_device(args.device)
    if resolved_device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(resolved_device)

    def _ckpt_train_fn(G: nn.Module, D: nn.Module, problem: Any, **kwargs: Any) -> dict[str, Any]:
        allowed = (
            "method", "niters", "g_lr", "g_betas", "d_lr", "d_betas",
            "lr_schedule", "gamma", "step_size", "noise", "G_iters", "D_iters",
            "omega", "search_G_steps", "search_D_steps", "tol_G", "tol_D",
            "wgan", "gan", "lsgan", "gp", "train_mse", "hard", "ntk", "energy",
            "dirname", "config",
        )
        filtered = {k: kwargs[k] for k in allowed if k in kwargs and k != "method"}
        return run_checkpointed_training(
            G,
            D,
            problem,
            g_rollback_rule=args.g_rollback_rule,
            checkpoint_every=args.checkpoint_every,
            max_chunk_seconds=args.max_chunk_seconds,
            resume=args.resume,
            stop_after_epoch=args.stop_after_epoch,
            compute_gamma_fn=compute_gamma,
            compute_rKr_gamma_fn=compute_rKr_gamma,
            calc_gp_fn=calc_gradient_penalty,
            save_arrays_fn=save_training_arrays,
            write_config_fn=write_config,
            **filtered,
        )

    selected_train_fn = train_ntk if args.use_upstream_trainer else _ckpt_train_fn

    t0 = time.perf_counter()
    try:
        res = upstream_exp.gan_experiment(
            pkey, params, device=str(resolved_device), train_fn=selected_train_fn
        )
        wall_elapsed_s = time.perf_counter() - t0
        problem_obj = upstream_exp.get_problem(pkey, params)
    finally:
        torch.set_default_device("cpu")

    if res.get("status") == "partial":
        _emit(
            "fit_chunk_paused",
            problem=args.problem,
            method=args.method,
            rollback=args.rollback,
            ablation_mode=args.ablation_mode,
            seed=int(args.seed),
            completed_epochs=int(res["completed_epochs"]),
            target_epochs=int(res["target_epochs"]),
            chunk_elapsed_s=round(float(res["chunk_elapsed_s"]), 4),
            cumulative_elapsed_s=round(float(res["cumulative_elapsed_s"]), 4),
            checkpoint_path=str(res["checkpoint_path"]),
        )
        return 0

    cumulative_elapsed_s = float(res.get("cumulative_elapsed_s", wall_elapsed_s))
    chunk_elapsed_s = float(res.get("chunk_elapsed_s", wall_elapsed_s))

    gen = res["model"].to(resolved_device)
    eval_metrics = _evaluate_independent(gen, problem_obj, args.problem, resolved_device)

    mses = res["mses"]
    val_hist = [float(v) for v in mses.get("val", [])]
    train_hist = [float(v) for v in mses.get("train", [])]
    trace_summary = _summarize_trace(res["losses"])

    audit = {
        "schema": "pinn_gan_table2_audit/v1",
        "upstream_sha": rev,
        "problem": args.problem,
        "pkey": pkey,
        "method": args.method,
        "rollback": args.rollback,
        "ablation_mode": args.ablation_mode,
        "g_rollback_rule": args.g_rollback_rule,
        "used_upstream_trainer": bool(args.use_upstream_trainer),
        "seed": int(args.seed),
        "niters": int(train_cfg["niters"]),
        "effective_training": {
            "G_iters": int(train_cfg["G_iters"]),
            "D_iters": int(train_cfg["D_iters"]),
            "ntk": bool(train_cfg["ntk"]),
            "energy": bool(train_cfg["energy"]),
            "g_lr": float(train_cfg["g_lr"]),
            "d_lr": float(train_cfg["d_lr"]),
            "step_size": int(train_cfg["step_size"]),
            "gamma": float(train_cfg["gamma"]),
            "noise": bool(train_cfg.get("noise", False)),
        },
        "device": str(resolved_device),
        "elapsed_s": cumulative_elapsed_s,
        "chunk_elapsed_s": chunk_elapsed_s,
        "peak_host_rss_bytes": _peak_host_rss_bytes(),
        "peak_cuda_allocated_bytes": (
            int(torch.cuda.max_memory_allocated(resolved_device))
            if resolved_device.type == "cuda"
            else None
        ),
        "history_summary": {
            "recorded_epochs": len(val_hist),
            "final_val_mse": float(val_hist[-1]) if val_hist else None,
            "best_val_mse": float(min(val_hist)) if val_hist else None,
            "final_train_mse": float(train_hist[-1]) if train_hist else None,
            "best_train_mse": float(min(train_hist)) if train_hist else None,
        },
        "independent_eval": eval_metrics,
        "rollback_trace": trace_summary,
    }

    audit_path = out_dir / "audit.json"
    _write_json_atomic(audit_path, audit)
    _emit(
        "fit_complete",
        problem=args.problem,
        method=args.method,
        rollback=args.rollback,
        ablation_mode=args.ablation_mode,
        g_rollback_rule=args.g_rollback_rule,
        seed=int(args.seed),
        niters=int(train_cfg["niters"]),
        elapsed_s=round(cumulative_elapsed_s, 4),
        chunk_elapsed_s=round(chunk_elapsed_s, 4),
        val_solution_mse=eval_metrics["val_solution_mse"],
        val_residual_mse=eval_metrics["val_residual_mse"],
        best_G_step_ge_2=trace_summary["best_G_step"].get("ge_2", 0),
        audit_path=str(audit_path),
    )
    return 0


def _run_verify_resume_parity(args: argparse.Namespace) -> int:
    """Compare unmodified upstream trainer (4 epochs) vs 2+2 chunked resume on CPU."""
    base_dir = Path(args.output_dir).resolve() / "verify_resume_parity"
    if base_dir.exists():
        shutil.rmtree(base_dir)
    up_dir = base_dir / "upstream_4ep"
    ckpt_dir = base_dir / "resumed_2plus2"

    common = {
        "problem": "lap1",
        "method": "gan",
        "rollback": "rb",
        "seed": 0,
        "niters": 4,
        "device": "cpu",
        "ablation_mode": "upstream",
        "g_rollback_rule": "upstream",
        "checkpoint_every": 2,
        "max_chunk_seconds": None,
    }

    rc = _run_fit(argparse.Namespace(**common, output_dir=str(up_dir), resume=False, stop_after_epoch=None, use_upstream_trainer=True))
    assert rc == 0
    rc = _run_fit(argparse.Namespace(**common, output_dir=str(ckpt_dir), resume=False, stop_after_epoch=2, use_upstream_trainer=False))
    assert rc == 0
    assert (ckpt_dir / "last.ckpt").is_file() and not (ckpt_dir / "audit.json").is_file()

    rc = _run_fit(argparse.Namespace(**common, output_dir=str(ckpt_dir), resume=True, stop_after_epoch=None, use_upstream_trainer=False))
    assert rc == 0
    assert (ckpt_dir / "audit.json").is_file()

    up_ckpt = torch.load(up_dir / "generator_final.pt", map_location="cpu")["generator_state_dict"]
    res_ckpt = torch.load(ckpt_dir / "generator_final.pt", map_location="cpu")["generator_state_dict"]
    max_param_delta = max(
        float(torch.max(torch.abs(up_ckpt[k].cpu() - res_ckpt[k].cpu())).item())
        for k in up_ckpt
    )

    up_val = np.load(up_dir / "val_mse.npy")
    res_val = np.load(ckpt_dir / "val_mse.npy")
    max_val_delta = float(np.max(np.abs(up_val - res_val)))

    up_steps = np.load(up_dir / "best_G_step.npy")
    res_steps = np.load(ckpt_dir / "best_G_step.npy")
    steps_match = bool(np.array_equal(up_steps, res_steps))

    passed = max_param_delta < 1e-12 and max_val_delta < 1e-12 and steps_match
    _emit(
        "resume_parity_complete",
        passed=passed,
        max_abs_param_delta=max_param_delta,
        max_abs_val_mse_delta=max_val_delta,
        best_G_steps_match=steps_match,
    )
    if not passed:
        raise AssertionError(
            f"Resume parity check failed: param_delta={max_param_delta}, val_delta={max_val_delta}, steps_match={steps_match}"
        )
    return 0


def _run_aggregate(args: argparse.Namespace) -> int:
    billing_usd = args.billing_usd
    resource_costs: dict[str, float] | None = None
    if args.billing_json:
        parsed_total, resource_costs = parse_billing_json(
            Path(args.billing_json), modal_app_id=args.modal_app_id
        )
        if billing_usd is None:
            billing_usd = parsed_total

    payload = aggregate_sweep(
        Path(args.sweep_dir),
        Path(args.repo_root),
        modal_app_id=args.modal_app_id,
        billing_usd=billing_usd,
        resource_costs_usd=resource_costs,
    )
    _emit(
        "aggregate_complete",
        run_id=payload["run_id"],
        verdict=payload["verdict"],
        scale=payload["scale"],
        n_fits=payload["n_fits"],
        total_fit_elapsed_s=round(float(payload["total_fit_elapsed_s"]), 4),
        billing_usd=payload["billing_usd"],
    )
    return 0


def _run_aggregate_ablation(args: argparse.Namespace) -> int:
    ab_dirs = [Path(p) for p in args.ablation_dirs]
    payload = aggregate_ablation(
        Path(args.sweep_dir),
        ab_dirs,
        Path(args.repo_root),
    )
    _emit("aggregate_ablation_complete", **payload)
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="PINN-GAN + NTK Rollback audit harness.")
    parser.add_argument(
        "--mode",
        choices=(
            "self_check",
            "audit_upstream_curves",
            "fit",
            "verify_resume_parity",
            "aggregate",
            "aggregate_ablation",
        ),
        default="self_check",
    )
    parser.add_argument("--problem", choices=ALL_PROBLEMS, default="lap1")
    parser.add_argument("--method", choices=CLAIM_METHODS, default="gan")
    parser.add_argument("--rollback", choices=ROLLBACK_ARMS, default="rb")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--niters", type=int, default=None)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--output-dir", default="outputs/pinn_gan_run")
    parser.add_argument(
        "--ablation-mode",
        choices=("upstream", "matched_20_20_norb"),
        default="upstream",
    )
    parser.add_argument("--g-rollback-rule", choices=("upstream", "strict"), default="upstream")
    parser.add_argument("--checkpoint-every", type=int, default=250)
    parser.add_argument("--max-chunk-seconds", type=float, default=None)
    parser.add_argument("--resume", dest="resume", action="store_true", default=True)
    parser.add_argument("--no-resume", dest="resume", action="store_false")
    parser.add_argument("--stop-after-epoch", type=int, default=None)
    parser.add_argument("--use-upstream-trainer", action="store_true", default=False)
    parser.add_argument("--sweep-dir", default="outputs/pinn-gan-sweep-t4-v1")
    parser.add_argument("--ablation-dirs", nargs="+", default=[])
    parser.add_argument("--repo-root", default=".")
    parser.add_argument("--modal-app-id", default=None)
    parser.add_argument("--billing-usd", type=float, default=None)
    parser.add_argument("--billing-json", default=None)
    return parser


def main() -> int:
    args = build_parser().parse_args()
    if args.mode == "self_check":
        return _run_self_check()
    if args.mode == "audit_upstream_curves":
        return _run_audit_upstream_curves()
    if args.mode == "verify_resume_parity":
        return _run_verify_resume_parity(args)
    if args.mode == "aggregate":
        return _run_aggregate(args)
    if args.mode == "aggregate_ablation":
        return _run_aggregate_ablation(args)
    return _run_fit(args)


if __name__ == "__main__":
    raise SystemExit(main())
