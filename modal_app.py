"""Decoupled Modal serverless GPU runner for PINN-GAN + NTK Rollback (arXiv:2605.15959v2)."""

from __future__ import annotations

import json
import subprocess
import time
from pathlib import Path
from typing import Any

import modal

ROOT = Path(__file__).resolve().parent
WORKDIR = "/reproduction"
ENTRYPOINT = "claims/pinn_gan_table2/run.sh"
OUTPUT = Path("/run-logs")

GPU = "L4"
CPU = 2
MEMORY_MIB = 8192
FIT_TIMEOUT_S = 5400
SWEEP_TIMEOUT_S = 12 * 3600
BUDGET_USD = 25.0
FIT_RETRIES = 1
# Modal L4 + CPU + RAM list-rate upper bound for conservative budget gating.
ESTIMATED_USD_PER_S = 0.000222 + CPU * 0.0000131 + (MEMORY_MIB / 1024) * 0.00000222
SETUP_RESERVE_USD = 2.0

app = modal.App("neurips26-pinn-gan-ntk")
volume = modal.Volume.from_name("neurips26-pinn-gan-logs", create_if_missing=True)

image = (
    modal.Image.debian_slim(python_version="3.11")
    .apt_install("git")
    .workdir(WORKDIR)
    .add_local_file(ROOT / "env/requirements.txt", f"{WORKDIR}/env/requirements.txt", copy=True)
    .run_commands(
        "python -m pip install --no-cache-dir torch==2.1.2 --index-url https://download.pytorch.org/whl/cu121",
        "python -m pip install --no-cache-dir -r env/requirements.txt",
    )
    .add_local_file(ROOT / "data/fetch.sh", f"{WORKDIR}/data/fetch.sh", copy=True)
    .run_commands("bash data/fetch.sh")
    .add_local_file(ROOT / ENTRYPOINT, f"{WORKDIR}/{ENTRYPOINT}", copy=True)
    .add_local_dir(
        ROOT / "claims/pinn_gan_table2/src",
        f"{WORKDIR}/claims/pinn_gan_table2/src",
        copy=True,
    )
    .env({"MPLBACKEND": "Agg", "PYTHONDONTWRITEBYTECODE": "1"})
)


def _validate_run_id(run_id: str) -> None:
    if not run_id or run_id in (".", "..") or any(ch in run_id for ch in ("/", "\\")):
        raise ValueError(f"Invalid run_id {run_id!r}; expected single directory name.")


def _fit_completed(audit_path: Path) -> dict[str, Any] | None:
    if not audit_path.is_file():
        return None
    try:
        data = json.loads(audit_path.read_text(encoding="utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError):
        return None
    if data.get("schema") == "pinn_gan_table2_audit/v1" and "independent_eval" in data:
        return data
    return None


def _write_json_atomic(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".json.tmp")
    try:
        tmp.write_text(json.dumps(payload, indent=2, allow_nan=False) + "\n", encoding="utf-8")
        tmp.replace(path)
    finally:
        tmp.unlink(missing_ok=True)


def check_budget(fit_count: int, max_fit_s: int = FIT_TIMEOUT_S) -> None:
    worst_gpu_s = fit_count * (1 + FIT_RETRIES) * max_fit_s
    worst_usd = SETUP_RESERVE_USD + worst_gpu_s * ESTIMATED_USD_PER_S
    if worst_usd > BUDGET_USD:
        raise RuntimeError(
            f"Worst-case timeout budget ${worst_usd:.2f} for {fit_count} fits "
            f"exceeds cap ${BUDGET_USD:.2f}"
        )


@app.function(
    image=image,
    gpu=GPU,
    cpu=CPU,
    memory=MEMORY_MIB,
    timeout=FIT_TIMEOUT_S,
    retries=modal.Retries(max_retries=FIT_RETRIES, initial_delay=5.0),
    block_network=True,
    volumes={str(OUTPUT): volume},
)
def run_fit(
    run_id: str,
    stage: str,
    problem: str,
    method: str,
    rollback: str,
    seed: int,
    niters: int | None = None,
    ablation_mode: str = "upstream",
) -> dict[str, Any]:
    """Run one offline PINN-GAN fit and persist audit.json + run.log on the volume."""
    _validate_run_id(run_id)
    volume.reload()

    unit_tag = f"{problem}_{method}_{rollback}_{ablation_mode}_seed{seed}"
    if niters is not None:
        unit_tag = f"{unit_tag}_n{niters}"
    out_dir = OUTPUT / run_id / stage / unit_tag
    out_dir.mkdir(parents=True, exist_ok=True)

    audit_path = out_dir / "audit.json"
    existing = _fit_completed(audit_path)
    if existing is not None:
        return {
            "unit": unit_tag,
            "resumed": True,
            "elapsed_s": existing["elapsed_s"],
            "val_solution_mse": existing["independent_eval"]["val_solution_mse"],
            "val_residual_mse": existing["independent_eval"]["val_residual_mse"],
        }

    cmd = [
        "bash",
        ENTRYPOINT,
        "--mode",
        "fit",
        "--problem",
        problem,
        "--method",
        method,
        "--rollback",
        rollback,
        "--seed",
        str(seed),
        "--device",
        "cuda:0",
        "--output-dir",
        str(out_dir),
        "--ablation-mode",
        ablation_mode,
    ]
    if niters is not None:
        cmd.extend(["--niters", str(niters)])

    log_path = out_dir / "run.log"
    tmp_log = out_dir / "run.log.tmp"
    started = time.monotonic()
    try:
        with tmp_log.open("w", encoding="utf-8") as handle:
            subprocess.run(
                cmd,
                cwd=WORKDIR,
                stdout=handle,
                stderr=subprocess.STDOUT,
                check=True,
                timeout=FIT_TIMEOUT_S - 60,
            )
        tmp_log.replace(log_path)
        completed = _fit_completed(audit_path)
        if completed is None:
            raise RuntimeError(f"Fit exited 0 without writing valid {audit_path}")
        volume.commit()
    except Exception:
        if tmp_log.is_file():
            print(tmp_log.read_text(encoding="utf-8", errors="replace")[-4000:], flush=True)
        raise
    finally:
        tmp_log.unlink(missing_ok=True)
        volume.commit()

    return {
        "unit": unit_tag,
        "resumed": False,
        "wall_s": time.monotonic() - started,
        "elapsed_s": completed["elapsed_s"],
        "val_solution_mse": completed["independent_eval"]["val_solution_mse"],
        "val_residual_mse": completed["independent_eval"]["val_residual_mse"],
    }


@app.function(
    image=image,
    cpu=0.5,
    memory=512,
    timeout=3600,
    block_network=False,
    volumes={str(OUTPUT): volume},
)
def orchestrate_pilot(
    run_id: str = "pinn-gan-pilot-v1",
    niters: int = 100,
) -> dict[str, Any]:
    """Run offline self-check, upstream curve parity audit, and 4 short L4 timing fits."""
    _validate_run_id(run_id)
    volume.reload()
    marker = OUTPUT / run_id / "pilot-complete.json"
    if marker.is_file():
        return json.loads(marker.read_text(encoding="utf-8"))

    self_check_out = subprocess.check_output(
        ["bash", ENTRYPOINT, "--mode", "self_check"], cwd=WORKDIR, text=True
    )
    curves_out = subprocess.check_output(
        ["bash", ENTRYPOINT, "--mode", "audit_upstream_curves"], cwd=WORKDIR, text=True
    )

    pilot_specs = [
        (run_id, "pilot", prob, "gan", rb, 0, niters, "upstream")
        for prob in ("lap1", "kle")
        for rb in ("rb", "norb")
    ]
    results = list(run_fit.starmap(pilot_specs))
    summary = {
        "run_id": run_id,
        "orchestrator_call_id": modal.current_function_call_id(),
        "niters": niters,
        "self_check_last_line": self_check_out.strip().splitlines()[-1],
        "upstream_curves_last_line": curves_out.strip().splitlines()[-1],
        "fits": results,
    }
    try:
        _write_json_atomic(marker, summary)
    finally:
        volume.commit()
    return summary


@app.function(
    image=image,
    cpu=0.5,
    memory=512,
    timeout=SWEEP_TIMEOUT_S,
    block_network=False,
    volumes={str(OUTPUT): volume},
)
def orchestrate_sweep(
    run_id: str = "pinn-gan-sweep-v1",
    problems: str = "lap1,kle",
    methods: str = "gan,lsgan",
    rollbacks: str = "rb,norb",
    seeds: str = "0,1,2",
    ablation_mode: str = "upstream",
) -> dict[str, Any]:
    """Run bounded multi-seed PINN-GAN + NTK Rollback sweep inside cloud container."""
    _validate_run_id(run_id)
    volume.reload()
    marker = OUTPUT / run_id / "sweep-complete.json"
    if marker.is_file():
        return json.loads(marker.read_text(encoding="utf-8"))

    prob_list = [p.strip() for p in problems.split(",") if p.strip()]
    meth_list = [m.strip() for m in methods.split(",") if m.strip()]
    rb_list = [r.strip() for r in rollbacks.split(",") if r.strip()]
    seed_list = [int(s.strip()) for s in seeds.split(",") if s.strip()]

    specs = [
        (run_id, "sweep", prob, meth, rb, seed, None, ablation_mode)
        for prob in prob_list
        for meth in meth_list
        for rb in rb_list
        for seed in seed_list
    ]
    check_budget(len(specs))
    results = list(run_fit.starmap(specs))
    summary = {
        "run_id": run_id,
        "orchestrator_call_id": modal.current_function_call_id(),
        "n_fits": len(results),
        "ablation_mode": ablation_mode,
        "fits": results,
    }
    try:
        _write_json_atomic(marker, summary)
    finally:
        volume.commit()
    return summary


@app.local_entrypoint()
def main(
    pilot: bool = False,
    sweep: bool = False,
    run_id: str = "",
    niters: int = 100,
    problems: str = "lap1,kle",
    methods: str = "gan,lsgan",
    rollbacks: str = "rb,norb",
    seeds: str = "0,1,2",
    ablation_mode: str = "upstream",
) -> None:
    if pilot == sweep:
        raise SystemExit("Pass exactly one of --pilot or --sweep.")
    if pilot:
        rid = run_id or "pinn-gan-pilot-v1"
        out = orchestrate_pilot.remote(run_id=rid, niters=niters)
        print(json.dumps(out, indent=2))
        return
    rid = run_id or "pinn-gan-sweep-v1"
    out = orchestrate_sweep.remote(
        run_id=rid,
        problems=problems,
        methods=methods,
        rollbacks=rollbacks,
        seeds=seeds,
        ablation_mode=ablation_mode,
    )
    print(json.dumps(out, indent=2))
