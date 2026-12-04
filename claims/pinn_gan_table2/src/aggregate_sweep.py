"""Offline aggregation for PINN-GAN + NTK Rollback multi-seed sweeps."""

from __future__ import annotations

import csv
import json
import math
import re
import statistics
from decimal import Decimal
from pathlib import Path
from typing import Any

import numpy as np

from pde_reference import TABLE2_PUBLISHED, UPSTREAM_PINNED_SHA

PROBLEM_ORDER = ("lap1", "kle", "pos", "burv", "rea")
METHOD_ORDER = ("lsgan", "gan")
ROLLBACK_ORDER = ("norb", "rb")
REGIME_ORDER = ("norb_1x1", "norb_20x20", "rb_upstream", "rb_strict")
FORBIDDEN_LOG_RE = re.compile(
    r"(?i)(?:[a-z]:\\|/run-logs\b|/__modal/volumes/|\bvo-[a-z0-9]{10,}\b)"
)


def _ensure_safe_text(text: str, label: str) -> str:
    match = FORBIDDEN_LOG_RE.search(text)
    if match:
        raise ValueError(
            f"Refusing to write {label}: forbidden path/id token {match.group(0)!r} detected."
        )
    return text


def _write_text_lf(path: Path, text: str, *, label: str) -> None:
    _ensure_safe_text(text, label)
    path.parent.mkdir(parents=True, exist_ok=True)
    normalized = text.replace("\r\n", "\n")
    tmp = path.with_suffix(path.suffix + ".tmp")
    try:
        with tmp.open("w", encoding="utf-8", newline="\n") as handle:
            handle.write(normalized)
        tmp.replace(path)
    finally:
        tmp.unlink(missing_ok=True)


def _write_json_lf(path: Path, payload: Any, *, label: str) -> None:
    _write_text_lf(
        path,
        json.dumps(payload, indent=2, allow_nan=False) + "\n",
        label=label,
    )


def _write_csv_lf(
    path: Path, fieldnames: list[str], rows: list[dict[str, Any]], *, label: str
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    try:
        with tmp.open("w", encoding="utf-8", newline="\n") as handle:
            writer = csv.DictWriter(handle, fieldnames=fieldnames, lineterminator="\n")
            writer.writeheader()
            for row in rows:
                writer.writerow(row)
        _ensure_safe_text(tmp.read_text(encoding="utf-8"), label)
        tmp.replace(path)
    finally:
        tmp.unlink(missing_ok=True)


def parse_billing_json(
    billing_path: Path, *, modal_app_id: str | None = None
) -> tuple[float, dict[str, float]]:
    """Parse Modal billing JSON entries into exact total USD and per-resource USD."""
    raw = json.loads(billing_path.read_text(encoding="utf-8-sig"))
    entries = raw if isinstance(raw, list) else [raw]
    total = Decimal("0")
    by_resource: dict[str, Decimal] = {}
    for item in entries:
        if modal_app_id and item.get("object_id") != modal_app_id:
            continue
        cost = Decimal(str(item["cost"]))
        total += cost
        res = item.get("resource")
        if res:
            by_resource[str(res)] = by_resource.get(str(res), Decimal("0")) + cost
    return float(total), {k: float(v) for k, v in sorted(by_resource.items())}


def summarize_positive_metric(values: list[float]) -> dict[str, float | int]:
    """Compute sample distribution summary for strictly positive or non-negative scalars."""
    if not values:
        raise ValueError("Cannot summarize empty metric list.")
    for val in values:
        if not math.isfinite(val):
            raise ValueError(f"Non-finite metric value encountered: {val!r}")
    mean_val = statistics.fmean(values)
    sd_val = statistics.stdev(values) if len(values) >= 2 else 0.0
    geom = (
        math.exp(statistics.fmean(math.log(v) for v in values))
        if all(v > 0.0 for v in values)
        else 0.0
    )
    return {
        "n": len(values),
        "mean": mean_val,
        "sample_sd": sd_val,
        "geom_mean": geom,
        "median": statistics.median(values),
        "min": min(values),
        "max": max(values),
    }


def evaluate_paired_arm(
    norb_vals: list[float],
    rb_vals: list[float],
    *,
    clear_gain_threshold: float = 10.0,
) -> dict[str, Any]:
    """Evaluate paired RB vs no-RB improvement across matched seeds."""
    if not norb_vals or len(norb_vals) != len(rb_vals):
        raise ValueError("Paired evaluation requires equal non-empty seed counts.")
    ratios = [n / max(r, 1e-300) for n, r in zip(norb_vals, rb_vals)]
    rb_wins = sum(1 for n, r in zip(norb_vals, rb_vals) if r < n)
    non_overlapping = max(rb_vals) < min(norb_vals)
    all_clear_gain = all(ratio >= clear_gain_threshold for ratio in ratios)
    if rb_wins == len(ratios) and non_overlapping and all_clear_gain:
        arm_verdict = "pass_within_confounded_budget"
    elif rb_wins == 0:
        arm_verdict = "fail_no_improvement"
    else:
        arm_verdict = "fail_multi_seed_stability"
    return {
        "paired_ratios_norb_over_rb": ratios,
        "ratio_summary": summarize_positive_metric(ratios),
        "rb_beats_norb_count": rb_wins,
        "seed_spread_non_overlapping": non_overlapping,
        "all_seeds_clear_gain": all_clear_gain,
        "arm_verdict": arm_verdict,
    }


def determine_overall_verdict(
    arm_statuses: dict[str, str],
    *,
    scale: str,
    ablation_mode: str,
) -> tuple[str, str]:
    """Deterministically map paired arm outcomes and experimental scope to verdict."""
    statuses = list(arm_statuses.values())
    if not statuses:
        raise ValueError("Cannot determine verdict with no paired arms.")
    passing = sum(1 for s in statuses if s.startswith("pass"))
    failing = len(statuses) - passing

    if passing == 0:
        return (
            "refuted",
            "Rollback failed to improve multi-seed validation MSE across all tested arms.",
        )
    if failing > 0:
        return (
            "inconclusive",
            "Mixed multi-seed outcomes: tested PDEs are reduced-scale, one arm fails "
            "multi-seed stability (overlaps no-RB spread). The primary sweep compares "
            "unequal inner-step budgets. Appendix H.3.3 reports matched 20:20 controls "
            "for kle/GAN and the distinct lap2/LSGAN configuration. It omits lap1 and kle/LSGAN.",
        )
    if scale != "full" or ablation_mode != "matched_20_20_norb":
        return (
            "inconclusive",
            "All tested arms passed, but scope is reduced or confounded by 20x inner steps.",
        )
    return (
        "verified",
        "All full-scope arms passed with multi-seed gains at matched inner step budgets.",
    )


def _subsample_epochs(niters: int, step: int = 25) -> list[int]:
    epochs = [1]
    epochs.extend(range(step, niters, step))
    if epochs[-1] != niters:
        epochs.append(niters)
    return sorted(set(epochs))


def classify_regime(audit: dict[str, Any]) -> str:
    """Classify a fit into one of the four causal experimental regimes."""
    rb = str(audit["rollback"])
    ablation_mode = str(audit["ablation_mode"])
    g_rule = str(audit["g_rollback_rule"])
    if rb == "norb" and ablation_mode == "upstream":
        return "norb_1x1"
    if rb == "norb" and ablation_mode == "matched_20_20_norb":
        return "norb_20x20"
    if rb == "rb" and g_rule == "upstream":
        return "rb_upstream"
    if rb == "rb" and g_rule == "strict":
        return "rb_strict"
    raise ValueError(
        f"Unrecognized regime: rollback={rb!r}, ablation_mode={ablation_mode!r}, g_rollback_rule={g_rule!r}"
    )


def _sort_key_for_fit(audit: dict[str, Any]) -> tuple[int, int, int, int, int]:
    prob = str(audit["problem"])
    meth = str(audit["method"])
    rb = str(audit["rollback"])
    regime = classify_regime(audit)
    p_idx = PROBLEM_ORDER.index(prob) if prob in PROBLEM_ORDER else 99
    m_idx = METHOD_ORDER.index(meth) if meth in METHOD_ORDER else 99
    r_idx = ROLLBACK_ORDER.index(rb) if rb in ROLLBACK_ORDER else 99
    reg_idx = REGIME_ORDER.index(regime) if regime in REGIME_ORDER else 99
    return (p_idx, m_idx, r_idx, reg_idx, int(audit["seed"]))


def _collect_sweep_fits(
    sweep_dir: Path,
    *,
    trajectory_mode: str = "rollback",
) -> tuple[dict[str, Any], list[dict[str, Any]], list[dict[str, Any]]]:
    """Load and validate all completed audit records and subsampled trajectories in a sweep dir."""
    sweep_dir = sweep_dir.resolve()
    complete_path = sweep_dir / "sweep-complete.json"
    if not complete_path.is_file():
        raise FileNotFoundError(f"Missing sweep completion marker: {complete_path}")
    sweep_complete = json.loads(complete_path.read_text(encoding="utf-8"))

    fit_dirs = sorted((sweep_dir / "sweep").iterdir())
    audits_with_dir: list[tuple[dict[str, Any], Path]] = []
    for fdir in fit_dirs:
        if not fdir.is_dir():
            continue
        audit_path = fdir / "audit.json"
        if not audit_path.is_file():
            raise FileNotFoundError(f"Incomplete fit directory without audit.json: {fdir}")
        audit = json.loads(audit_path.read_text(encoding="utf-8"))
        audit["unit"] = fdir.name
        audits_with_dir.append((audit, fdir))

    audits_with_dir.sort(key=lambda pair: _sort_key_for_fit(pair[0]))
    if len(audits_with_dir) != int(sweep_complete.get("n_fits", len(audits_with_dir))):
        raise RuntimeError(
            f"Fit count mismatch in {sweep_dir}: found {len(audits_with_dir)} audits vs "
            f"sweep-complete n_fits={sweep_complete.get('n_fits')}"
        )

    per_fit_rows: list[dict[str, Any]] = []
    trajectory_rows: list[dict[str, Any]] = []

    for audit, fdir in audits_with_dir:
        prob = str(audit["problem"])
        meth = str(audit["method"])
        rb = str(audit["rollback"])
        regime = classify_regime(audit)
        seed = int(audit["seed"])
        niters = int(audit["niters"])

        ev = audit["independent_eval"]
        dense = ev["dense_interior"]
        hist = audit["history_summary"]
        rt = audit["rollback_trace"]
        bg = rt["best_G_step"]
        bd = rt["best_D_step"]
        count = max(int(bg["count"]), 1)
        eq0_frac = int(bg["eq_0"]) / count
        silent_fail_frac = (int(bg["eq_0"]) + int(bg["eq_1"])) / count

        fit_record = {
            "unit": audit["unit"],
            "problem": prob,
            "method": meth,
            "rollback": rb,
            "regime": regime,
            "ablation_mode": str(audit["ablation_mode"]),
            "g_rollback_rule": str(audit["g_rollback_rule"]),
            "seed": seed,
            "niters": niters,
            "elapsed_s": float(audit["elapsed_s"]),
            "val_solution_mse": float(ev["val_solution_mse"]),
            "val_solution_rel_l2": float(ev["val_solution_rel_l2"]),
            "val_solution_max_abs": float(ev["val_solution_max_abs"]),
            "val_residual_mse": float(ev["val_residual_mse"]),
            "val_residual_energy": float(ev["val_residual_energy"]),
            "dense_solution_mse": float(dense["solution_mse"]),
            "dense_residual_mse": float(dense["residual_mse"]),
            "final_train_mse": float(hist["final_train_mse"]),
            "best_val_mse": float(hist["best_val_mse"]),
            "best_G_step_eq0": int(bg["eq_0"]),
            "best_G_step_eq1": int(bg["eq_1"]),
            "best_G_step_ge2": int(bg["ge_2"]),
            "best_G_step_eq0_frac": float(eq0_frac),
            "best_G_step_silent_fail_frac": float(silent_fail_frac),
            "best_G_step_mean": float(bg["mean"]),
            "best_D_step_eq0": int(bd["eq_0"]),
            "best_D_step_eq1": int(bd["eq_1"]),
            "best_D_step_ge2": int(bd["ge_2"]),
            "rKr_gamma_positive_ratio": float(rt["rKr_gamma_positive_ratio"]),
            "peak_host_rss_bytes": int(audit["peak_host_rss_bytes"]),
            "peak_cuda_allocated_bytes": int(audit["peak_cuda_allocated_bytes"]),
        }
        for key, value in fit_record.items():
            if isinstance(value, float) and not math.isfinite(value):
                raise ValueError(f"Non-finite {key} in {audit['unit']}: {value}")
        per_fit_rows.append(fit_record)

        val_arr = np.load(fdir / "val_mse.npy")
        train_arr = np.load(fdir / "train_mse.npy")
        energy_arr = np.load(fdir / "residual_energy_loss.npy")
        g_step_arr = np.load(fdir / "best_G_step.npy")
        for arr_name, arr in (
            ("val_mse.npy", val_arr),
            ("train_mse.npy", train_arr),
            ("residual_energy_loss.npy", energy_arr),
            ("best_G_step.npy", g_step_arr),
        ):
            if len(arr) != niters or not np.all(np.isfinite(arr)):
                raise RuntimeError(f"Invalid trajectory {arr_name} in {fdir}")

        for ep in _subsample_epochs(niters, step=25):
            idx = ep - 1
            row_t: dict[str, Any] = {
                "problem": prob,
                "method": meth,
            }
            if trajectory_mode == "regime":
                row_t["regime"] = regime
            else:
                row_t["rollback"] = rb
            row_t.update(
                {
                    "seed": seed,
                    "epoch": ep,
                    "val_mse": float(val_arr[idx]),
                    "train_mse": float(train_arr[idx]),
                    "residual_energy": float(energy_arr[idx]),
                    "best_G_step": int(g_step_arr[idx]),
                }
            )
            trajectory_rows.append(row_t)

    return sweep_complete, per_fit_rows, trajectory_rows


def aggregate_sweep(
    sweep_dir: Path,
    repo_root: Path,
    *,
    modal_app_id: str | None = None,
    billing_usd: float | None = None,
    resource_costs_usd: dict[str, float] | None = None,
) -> dict[str, Any]:
    """Aggregate completed fits, write results.json, logs, and backing CSVs."""
    repo_root = repo_root.resolve()
    sweep_complete, raw_rows, trajectory_rows = _collect_sweep_fits(
        sweep_dir, trajectory_mode="rollback"
    )
    per_fit_rows: list[dict[str, Any]] = []
    jsonl_lines: list[str] = []
    grouped: dict[tuple[str, str, str], list[dict[str, Any]]] = {}
    problems_seen: list[str] = []

    for rec in raw_rows:
        fit_record = {k: v for k, v in rec.items() if k not in ("regime", "best_G_step_eq0_frac")}
        prob = str(fit_record["problem"])
        meth = str(fit_record["method"])
        rb = str(fit_record["rollback"])
        if prob not in problems_seen:
            problems_seen.append(prob)
        per_fit_rows.append(fit_record)
        jsonl_lines.append(json.dumps(fit_record, allow_nan=False))
        grouped.setdefault((prob, meth, rb), []).append(fit_record)

    paired_comparisons: dict[str, Any] = {}
    arm_statuses: dict[str, str] = {}
    for prob in problems_seen:
        for meth in METHOD_ORDER:
            norb_fits = sorted(grouped.get((prob, meth, "norb"), []), key=lambda r: r["seed"])
            rb_fits = sorted(grouped.get((prob, meth, "rb"), []), key=lambda r: r["seed"])
            if not norb_fits or not rb_fits:
                continue
            norb_by_seed = {r["seed"]: r for r in norb_fits}
            rb_by_seed = {r["seed"]: r for r in rb_fits}
            common_seeds = sorted(set(norb_by_seed) & set(rb_by_seed))
            pair_eval = evaluate_paired_arm(
                [norb_by_seed[s]["val_solution_mse"] for s in common_seeds],
                [rb_by_seed[s]["val_solution_mse"] for s in common_seeds],
            )
            pub_norb_val = float(TABLE2_PUBLISHED[prob][f"{meth}_norb"][0])  # type: ignore[index]
            pub_rb_val = float(TABLE2_PUBLISHED[prob][f"{meth}_rb"][0])  # type: ignore[index]
            res_ratios = [
                norb_by_seed[s]["val_residual_mse"] / max(rb_by_seed[s]["val_residual_mse"], 1e-300)
                for s in common_seeds
            ]
            pair_key = f"{prob}_{meth}"
            arm_statuses[pair_key] = pair_eval["arm_verdict"]
            paired_comparisons[pair_key] = {
                "problem": prob,
                "display_name": str(TABLE2_PUBLISHED[prob]["display_name"]),
                "method": meth,
                "seeds": common_seeds,
                "published_val_ratio_norb_over_rb": pub_norb_val / max(pub_rb_val, 1e-300),
                "res_ratio_summary": summarize_positive_metric(res_ratios),
                **pair_eval,
            }

    summary_rows: list[dict[str, Any]] = []
    arm_summaries: dict[str, Any] = {}
    for prob in problems_seen:
        for meth in METHOD_ORDER:
            for rb in ROLLBACK_ORDER:
                fits = grouped.get((prob, meth, rb), [])
                if not fits:
                    continue
                pub_val, pub_train = TABLE2_PUBLISHED[prob][f"{meth}_{rb}"]  # type: ignore[misc]
                val_stats = summarize_positive_metric([r["val_solution_mse"] for r in fits])
                res_stats = summarize_positive_metric([r["val_residual_mse"] for r in fits])
                dense_stats = summarize_positive_metric([r["dense_solution_mse"] for r in fits])
                elapsed_stats = summarize_positive_metric([r["elapsed_s"] for r in fits])
                silent_stats = summarize_positive_metric(
                    [r["best_G_step_silent_fail_frac"] for r in fits]
                )
                rkr_stats = summarize_positive_metric(
                    [r["rKr_gamma_positive_ratio"] for r in fits]
                )
                pair_info = paired_comparisons[f"{prob}_{meth}"]
                arm_key = f"{prob}_{meth}_{rb}"
                arm_summaries[arm_key] = {
                    "problem": prob,
                    "display_name": str(TABLE2_PUBLISHED[prob]["display_name"]),
                    "method": meth,
                    "rollback": rb,
                    "niters": int(fits[0]["niters"]),
                    "published_val_mse": float(pub_val),
                    "published_train_mse": float(pub_train),
                    "val_solution_mse": val_stats,
                    "val_residual_mse": res_stats,
                    "dense_solution_mse": dense_stats,
                    "elapsed_s": elapsed_stats,
                    "best_G_silent_fail_frac": silent_stats,
                    "rKr_gamma_positive_ratio": rkr_stats,
                }
                summary_rows.append(
                    {
                        "problem": prob,
                        "display_name": str(TABLE2_PUBLISHED[prob]["display_name"]),
                        "method": meth,
                        "rollback": rb,
                        "niters": int(fits[0]["niters"]),
                        "n_seeds": len(fits),
                        "published_val_mse": float(pub_val),
                        "published_train_mse": float(pub_train),
                        "val_mse_mean": val_stats["mean"],
                        "val_mse_sd": val_stats["sample_sd"],
                        "val_mse_geom_mean": val_stats["geom_mean"],
                        "val_mse_min": val_stats["min"],
                        "val_mse_max": val_stats["max"],
                        "res_mse_mean": res_stats["mean"],
                        "res_mse_sd": res_stats["sample_sd"],
                        "res_mse_geom_mean": res_stats["geom_mean"],
                        "dense_mse_mean": dense_stats["mean"],
                        "elapsed_s_mean": elapsed_stats["mean"],
                        "elapsed_s_sd": elapsed_stats["sample_sd"],
                        "best_G_silent_fail_frac_mean": silent_stats["mean"],
                        "rKr_pos_ratio_mean": rkr_stats["mean"],
                        "paired_ratio_min": pair_info["ratio_summary"]["min"],
                        "paired_ratio_geom_mean": pair_info["ratio_summary"]["geom_mean"],
                        "paired_ratio_max": pair_info["ratio_summary"]["max"],
                        "rb_beats_norb_count": pair_info["rb_beats_norb_count"],
                        "seed_spread_non_overlapping": pair_info["seed_spread_non_overlapping"],
                        "arm_verdict": pair_info["arm_verdict"],
                    }
                )

    scale = "full" if len(problems_seen) == 5 else "reduced"
    ablation_mode = str(sweep_complete.get("ablation_mode", "upstream"))
    verdict, verdict_reason = determine_overall_verdict(
        arm_statuses, scale=scale, ablation_mode=ablation_mode
    )

    total_elapsed_s = sum(r["elapsed_s"] for r in per_fit_rows)
    quantities: list[dict[str, Any]] = []
    for prob in problems_seen:
        for meth in METHOD_ORDER:
            for rb in ROLLBACK_ORDER:
                fits = sorted(grouped.get((prob, meth, rb), []), key=lambda r: r["seed"])
                if not fits:
                    continue
                pub_val = float(TABLE2_PUBLISHED[prob][f"{meth}_{rb}"][0])  # type: ignore[index]
                measured = [r["val_solution_mse"] for r in fits]
                quantities.append(
                    {
                        "key": f"{prob}_{meth}_{rb}_val_solution_mse",
                        "paper_value": pub_val,
                        "measured": measured,
                        "unit": "MSE",
                        "direction": "lower_is_better",
                        "tolerance": {"rel": 0.5},
                        "mean": statistics.fmean(measured),
                        "sample_sd": statistics.stdev(measured) if len(measured) >= 2 else 0.0,
                        "geom_mean": math.exp(statistics.fmean(math.log(v) for v in measured)),
                    }
                )

    results_payload = {
        "schema": "neurips26-repro/results/v1",
        "claim_id": "2605.15959/claim-table2-ntk-rollback",
        "upstream_revision": UPSTREAM_PINNED_SHA,
        "verdict": verdict,
        "verdict_reason": verdict_reason,
        "scale": scale,
        "run_id": str(sweep_complete["run_id"]),
        "modal_app_id": modal_app_id,
        "orchestrator_call_id": str(sweep_complete["orchestrator_call_id"]),
        "gpu": str(sweep_complete["gpu"]),
        "ablation_mode": ablation_mode,
        "g_rollback_rule": str(sweep_complete.get("g_rollback_rule", "upstream")),
        "problems_tested": problems_seen,
        "problems_unrun": [p for p in PROBLEM_ORDER if p not in problems_seen],
        "seeds": sorted({r["seed"] for r in per_fit_rows}),
        "n_fits": len(per_fit_rows),
        "rounds": int(sweep_complete["rounds"]),
        "total_fit_elapsed_s": total_elapsed_s,
        "total_fit_gpu_hours": total_elapsed_s / 3600.0,
        "billing_usd": billing_usd,
        "resource_costs_usd": resource_costs_usd,
        "quantities": quantities,
        "arm_summaries": arm_summaries,
        "paired_comparisons": paired_comparisons,
        "fits": per_fit_rows,
    }

    claim_dir = repo_root / "claims" / "pinn_gan_table2"
    figures_dir = repo_root / "figures"

    _write_json_lf(claim_dir / "results.json", results_payload, label="results.json")
    _write_json_lf(
        claim_dir / "logs" / "sweep-complete.json",
        sweep_complete,
        label="logs/sweep-complete.json",
    )
    _write_text_lf(
        claim_dir / "logs" / "per_fit_audit_summary.jsonl",
        "\n".join(jsonl_lines) + "\n",
        label="logs/per_fit_audit_summary.jsonl",
    )
    _write_csv_lf(
        figures_dir / "pinn_gan_table2_per_fit.csv",
        list(per_fit_rows[0].keys()),
        per_fit_rows,
        label="figures/pinn_gan_table2_per_fit.csv",
    )
    _write_csv_lf(
        figures_dir / "pinn_gan_table2_summary.csv",
        list(summary_rows[0].keys()),
        summary_rows,
        label="figures/pinn_gan_table2_summary.csv",
    )
    _write_csv_lf(
        figures_dir / "pinn_gan_training_trajectories.csv",
        list(trajectory_rows[0].keys()),
        trajectory_rows,
        label="figures/pinn_gan_training_trajectories.csv",
    )
    return results_payload


def _ablation_complete_filename(sweep_complete: dict[str, Any], fits: list[dict[str, Any]]) -> str:
    mode = str(sweep_complete.get("ablation_mode", "upstream"))
    g_rule = str(sweep_complete.get("g_rollback_rule", "upstream"))
    if mode == "matched_20_20_norb":
        return "ablation-20x20-complete.json"
    if g_rule == "strict":
        probs = {str(r["problem"]) for r in fits}
        meths = {str(r["method"]) for r in fits}
        if probs == {"kle"} and meths == {"lsgan"}:
            return "ablation-strict-kle-lsgan-complete.json"
        if probs == {"lap1"} and meths == {"gan"}:
            return "ablation-strict-lap1-gan-complete.json"
    return f"{sweep_complete['run_id']}-complete.json"


def aggregate_ablation(
    primary_sweep_dir: Path,
    ablation_dirs: list[Path],
    repo_root: Path,
) -> dict[str, Any]:
    """Aggregate primary + C1 causal ablations without modifying results.json."""
    if not ablation_dirs:
        raise ValueError("Expected at least one causal ablation directory.")
    repo_root = repo_root.resolve()
    claim_dir = repo_root / "claims" / "pinn_gan_table2"
    figures_dir = repo_root / "figures"

    _, primary_rows, _ = _collect_sweep_fits(primary_sweep_dir, trajectory_mode="regime")
    ablation_rows: list[dict[str, Any]] = []
    ablation_trajectories: list[dict[str, Any]] = []
    ablation_complete_payloads: list[tuple[str, dict[str, Any]]] = []

    for ab_dir in ablation_dirs:
        sc, rows, traj = _collect_sweep_fits(ab_dir, trajectory_mode="regime")
        ablation_rows.extend(rows)
        ablation_trajectories.extend(traj)
        ablation_complete_payloads.append((_ablation_complete_filename(sc, rows), sc))

    ablation_rows.sort(key=_sort_key_for_fit)
    combined_rows = sorted(primary_rows + ablation_rows, key=_sort_key_for_fit)

    grouped: dict[tuple[str, str, str], list[dict[str, Any]]] = {}
    problems_seen: list[str] = []
    for row in combined_rows:
        prob = str(row["problem"])
        meth = str(row["method"])
        regime = str(row["regime"])
        if prob not in problems_seen:
            problems_seen.append(prob)
        grouped.setdefault((prob, meth, regime), []).append(row)

    arm_geom: dict[tuple[str, str, str], float] = {}
    for key, fits in grouped.items():
        arm_geom[key] = float(
            summarize_positive_metric([float(r["val_solution_mse"]) for r in fits])["geom_mean"]
        )

    summary_rows: list[dict[str, Any]] = []
    for prob in problems_seen:
        for meth in METHOD_ORDER:
            gm_1x1 = arm_geom.get((prob, meth, "norb_1x1"))
            gm_20x20 = arm_geom.get((prob, meth, "norb_20x20"))
            for regime in REGIME_ORDER:
                fits = grouped.get((prob, meth, regime), [])
                if not fits:
                    continue
                val_stats = summarize_positive_metric([float(r["val_solution_mse"]) for r in fits])
                res_stats = summarize_positive_metric([float(r["val_residual_mse"]) for r in fits])
                dense_stats = summarize_positive_metric([float(r["dense_solution_mse"]) for r in fits])
                elapsed_stats = summarize_positive_metric([float(r["elapsed_s"]) for r in fits])
                eq0_stats = summarize_positive_metric(
                    [float(r["best_G_step_eq0_frac"]) for r in fits]
                )
                silent_stats = summarize_positive_metric(
                    [float(r["best_G_step_silent_fail_frac"]) for r in fits]
                )
                rkr_stats = summarize_positive_metric(
                    [float(r["rKr_gamma_positive_ratio"]) for r in fits]
                )
                gm_here = float(val_stats["geom_mean"])
                summary_rows.append(
                    {
                        "problem": prob,
                        "display_name": str(TABLE2_PUBLISHED[prob]["display_name"]),
                        "method": meth,
                        "regime": regime,
                        "niters": int(fits[0]["niters"]),
                        "n_seeds": len(fits),
                        "val_mse_mean": val_stats["mean"],
                        "val_mse_sd": val_stats["sample_sd"],
                        "val_mse_geom_mean": gm_here,
                        "val_mse_min": val_stats["min"],
                        "val_mse_max": val_stats["max"],
                        "res_mse_geom_mean": res_stats["geom_mean"],
                        "dense_mse_geom_mean": dense_stats["geom_mean"],
                        "elapsed_s_mean": elapsed_stats["mean"],
                        "best_G_eq0_frac_mean": eq0_stats["mean"],
                        "best_G_silent_fail_frac_mean": silent_stats["mean"],
                        "rKr_pos_ratio_mean": rkr_stats["mean"],
                        "geom_ratio_vs_norb_1x1": (
                            gm_1x1 / max(gm_here, 1e-300) if gm_1x1 is not None else ""
                        ),
                        "geom_ratio_vs_norb_20x20": (
                            gm_20x20 / max(gm_here, 1e-300) if gm_20x20 is not None else ""
                        ),
                    }
                )

    per_fit_clean_fields = [k for k in combined_rows[0].keys() if k != "best_G_step_eq0_frac"]
    per_fit_export = [{k: r[k] for k in per_fit_clean_fields} for r in combined_rows]
    ablation_jsonl = "\n".join(
        json.dumps({k: r[k] for k in per_fit_clean_fields}, allow_nan=False)
        for r in ablation_rows
    )

    for fname, sc_payload in ablation_complete_payloads:
        _write_json_lf(claim_dir / "logs" / fname, sc_payload, label=f"logs/{fname}")

    _write_text_lf(
        claim_dir / "logs" / "ablation_per_fit_audit_summary.jsonl",
        ablation_jsonl + "\n",
        label="logs/ablation_per_fit_audit_summary.jsonl",
    )
    _write_csv_lf(
        figures_dir / "pinn_gan_causal_ablation_per_fit.csv",
        per_fit_clean_fields,
        per_fit_export,
        label="figures/pinn_gan_causal_ablation_per_fit.csv",
    )
    _write_csv_lf(
        figures_dir / "pinn_gan_causal_ablation_summary.csv",
        list(summary_rows[0].keys()),
        summary_rows,
        label="figures/pinn_gan_causal_ablation_summary.csv",
    )
    _write_csv_lf(
        figures_dir / "pinn_gan_causal_ablation_trajectories.csv",
        list(ablation_trajectories[0].keys()),
        ablation_trajectories,
        label="figures/pinn_gan_causal_ablation_trajectories.csv",
    )
    return {
        "n_primary_fits": len(primary_rows),
        "n_ablation_fits": len(ablation_rows),
        "n_combined_fits": len(combined_rows),
        "n_summary_groups": len(summary_rows),
        "n_trajectory_rows": len(ablation_trajectories),
        "ablation_elapsed_s": sum(float(r["elapsed_s"]) for r in ablation_rows),
    }
