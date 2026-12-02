"""Decoupled Modal serverless GPU/CPU runner with chunked checkpoint resume (arXiv:2605.15959v2)."""

from __future__ import annotations

import json
import shutil
import subprocess
import time
from pathlib import Path
from typing import Any

import modal

ROOT = Path(__file__).resolve().parent
WORKDIR = "/reproduction"
ENTRYPOINT = "claims/pinn_gan_table2/run.sh"
OUTPUT = Path("/run-logs")

CPU = 2
MEMORY_MIB = 8192
FIT_TIMEOUT_S = 5400
CPU_TIMEOUT_S = 1800
SWEEP_TIMEOUT_S = 12 * 3600
DEFAULT_CHUNK_SECONDS = 3300
DEFAULT_CHECKPOINT_EVERY = 250
FIT_RETRIES = 1
SETUP_RESERVE_USD = 2.0

# Modal list rates per second (GPU + 2 vCPU/cores + 8 GiB RAM, USD/s).
GPU_RATE_PER_S = {
    "L4": 0.000222,
    "T4": 0.000164,
    "CPU": 0.0,
}
HOST_RATE_PER_S = CPU * 0.0000131 + (MEMORY_MIB / 1024) * 0.00000222

app = modal.App("neurips26-pinn-gan-ntk")
volume = modal.Volume.from_name("neurips26-pinn-gan-logs", create_if_missing=True)

image = (
    modal.Image.debian_slim(python_version="3.11")
    .apt_install("git")
    .workdir(WORKDIR)
    .add_local_file(ROOT / "env/requirements.txt", f"{WORKDIR}/env/requirements.txt", copy=True)
    .run_commands("python -m pip install --no-cache-dir -r env/requirements.txt")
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


def _unit_tag(
    problem: str,
    method: str,
    rollback: str,
    ablation_mode: str,
    seed: int,
    niters: int | None = None,
    g_rollback_rule: str = "upstream",
) -> str:
    tag = f"{problem}_{method}_{rollback}_{ablation_mode}"
    if g_rollback_rule != "upstream":
        tag = f"{tag}_{g_rollback_rule}"
    tag = f"{tag}_seed{seed}"
    if niters is not None:
        tag = f"{tag}_n{niters}"
    return tag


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


def _parse_last_json_line(log_text: str) -> dict[str, Any] | None:
    for line in reversed(log_text.splitlines()):
        s = line.strip()
        if s.startswith("{") and s.endswith("}"):
            try:
                return json.loads(s)
            except json.JSONDecodeError:
                continue
    return None


def check_sweep_budget(
    fit_count: int,
    *,
    gpu: str = "L4",
    estimated_gpu_hours: float | None = None,
    budget_usd: float = 65.0,
) -> float:
    if gpu not in GPU_RATE_PER_S:
        raise ValueError(f"Unsupported GPU selector {gpu!r}")
    usd_per_s = GPU_RATE_PER_S[gpu] + HOST_RATE_PER_S
    if estimated_gpu_hours is not None:
        est_usd = SETUP_RESERVE_USD + estimated_gpu_hours * 3600.0 * usd_per_s
    else:
        est_usd = SETUP_RESERVE_USD + fit_count * FIT_TIMEOUT_S * usd_per_s
    if est_usd > budget_usd:
        raise RuntimeError(
            f"Estimated sweep budget ${est_usd:.2f} ({gpu}, {fit_count} fits) "
            f"exceeds cap ${budget_usd:.2f}"
        )
    return est_usd


def _execute_fit_chunk(
    run_id: str,
    stage: str,
    problem: str,
    method: str,
    rollback: str,
    seed: int,
    niters: int | None,
    ablation_mode: str,
    g_rollback_rule: str,
    checkpoint_every: int,
    max_chunk_seconds: int | None,
    stop_after_epoch: int | None,
    device_arg: str,
    hardware_label: str,
    timeout_s: int,
) -> dict[str, Any]:
    _validate_run_id(run_id)
    volume.reload()

    unit = _unit_tag(
        problem, method, rollback, ablation_mode, seed, niters, g_rollback_rule
    )
    out_dir = OUTPUT / run_id / stage / unit
    out_dir.mkdir(parents=True, exist_ok=True)

    audit_path = out_dir / "audit.json"
    existing = _fit_completed(audit_path)
    if existing is not None:
        return {
            "status": "complete",
            "resumed": True,
            "unit": unit,
            "hardware": hardware_label,
            "completed_epochs": existing["niters"],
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
        device_arg,
        "--output-dir",
        str(out_dir),
        "--ablation-mode",
        ablation_mode,
        "--g-rollback-rule",
        g_rollback_rule,
        "--checkpoint-every",
        str(checkpoint_every),
        "--resume",
    ]
    if niters is not None:
        cmd.extend(["--niters", str(niters)])
    if max_chunk_seconds is not None:
        cmd.extend(["--max-chunk-seconds", str(max_chunk_seconds)])
    if stop_after_epoch is not None:
        cmd.extend(["--stop-after-epoch", str(stop_after_epoch)])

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
                timeout=timeout_s - 60,
            )
        log_text = tmp_log.read_text(encoding="utf-8", errors="replace")
        tmp_log.replace(log_path)
        event = _parse_last_json_line(log_text) or {}
        if event.get("event") == "fit_chunk_paused":
            done_ep = int(event["completed_epochs"])
            shutil.copy2(log_path, out_dir / f"chunk_ep{done_ep:04d}.log")
            volume.commit()
            return {
                "status": "partial",
                "resumed": False,
                "unit": unit,
                "hardware": hardware_label,
                "wall_s": time.monotonic() - started,
                "completed_epochs": done_ep,
                "target_epochs": int(event["target_epochs"]),
                "chunk_elapsed_s": float(event["chunk_elapsed_s"]),
                "elapsed_s": float(event["cumulative_elapsed_s"]),
            }

        completed = _fit_completed(audit_path)
        if completed is None:
            raise RuntimeError(f"Fit exited 0 without valid {audit_path} or chunk pause")
        shutil.copy2(log_path, out_dir / f"chunk_ep{int(completed['niters']):04d}.log")
        volume.commit()
        return {
            "status": "complete",
            "resumed": False,
            "unit": unit,
            "hardware": hardware_label,
            "wall_s": time.monotonic() - started,
            "completed_epochs": int(completed["niters"]),
            "elapsed_s": float(completed["elapsed_s"]),
            "chunk_elapsed_s": float(completed.get("chunk_elapsed_s", completed["elapsed_s"])),
            "val_solution_mse": completed["independent_eval"]["val_solution_mse"],
            "val_residual_mse": completed["independent_eval"]["val_residual_mse"],
        }
    except Exception:
        if tmp_log.is_file():
            print(tmp_log.read_text(encoding="utf-8", errors="replace")[-4000:], flush=True)
        raise
    finally:
        tmp_log.unlink(missing_ok=True)
        volume.commit()


@app.function(
    image=image,
    gpu="L4",
    cpu=CPU,
    memory=MEMORY_MIB,
    timeout=FIT_TIMEOUT_S,
    retries=modal.Retries(max_retries=FIT_RETRIES, initial_delay=5.0),
    block_network=True,
    volumes={str(OUTPUT): volume},
)
def run_fit_chunk(
    run_id: str,
    stage: str,
    problem: str,
    method: str,
    rollback: str,
    seed: int,
    niters: int | None = None,
    ablation_mode: str = "upstream",
    g_rollback_rule: str = "upstream",
    checkpoint_every: int = DEFAULT_CHECKPOINT_EVERY,
    max_chunk_seconds: int | None = DEFAULT_CHUNK_SECONDS,
    stop_after_epoch: int | None = None,
) -> dict[str, Any]:
    """Run one chunk (up to max_chunk_seconds) of a PINN-GAN fit on NVIDIA L4."""
    return _execute_fit_chunk(
        run_id,
        stage,
        problem,
        method,
        rollback,
        seed,
        niters,
        ablation_mode,
        g_rollback_rule,
        checkpoint_every,
        max_chunk_seconds,
        stop_after_epoch,
        device_arg="cuda:0",
        hardware_label="L4",
        timeout_s=FIT_TIMEOUT_S,
    )


@app.function(
    image=image,
    gpu="T4",
    cpu=CPU,
    memory=MEMORY_MIB,
    timeout=FIT_TIMEOUT_S,
    retries=modal.Retries(max_retries=FIT_RETRIES, initial_delay=5.0),
    block_network=True,
    volumes={str(OUTPUT): volume},
)
def run_fit_chunk_t4(
    run_id: str,
    stage: str,
    problem: str,
    method: str,
    rollback: str,
    seed: int,
    niters: int | None = None,
    ablation_mode: str = "upstream",
    g_rollback_rule: str = "upstream",
    checkpoint_every: int = DEFAULT_CHECKPOINT_EVERY,
    max_chunk_seconds: int | None = DEFAULT_CHUNK_SECONDS,
    stop_after_epoch: int | None = None,
) -> dict[str, Any]:
    """Run one chunk of a PINN-GAN fit on NVIDIA T4."""
    return _execute_fit_chunk(
        run_id,
        stage,
        problem,
        method,
        rollback,
        seed,
        niters,
        ablation_mode,
        g_rollback_rule,
        checkpoint_every,
        max_chunk_seconds,
        stop_after_epoch,
        device_arg="cuda:0",
        hardware_label="T4",
        timeout_s=FIT_TIMEOUT_S,
    )


@app.function(
    image=image,
    cpu=CPU,
    memory=MEMORY_MIB,
    timeout=CPU_TIMEOUT_S,
    retries=modal.Retries(max_retries=FIT_RETRIES, initial_delay=5.0),
    block_network=True,
    volumes={str(OUTPUT): volume},
)
def run_fit_chunk_cpu(
    run_id: str,
    stage: str,
    problem: str,
    method: str,
    rollback: str,
    seed: int,
    niters: int | None = None,
    ablation_mode: str = "upstream",
    g_rollback_rule: str = "upstream",
    checkpoint_every: int = DEFAULT_CHECKPOINT_EVERY,
    max_chunk_seconds: int | None = None,
    stop_after_epoch: int | None = None,
) -> dict[str, Any]:
    """Run one chunk of a PINN-GAN fit on CPU (2 cores, 8 GiB RAM)."""
    return _execute_fit_chunk(
        run_id,
        stage,
        problem,
        method,
        rollback,
        seed,
        niters,
        ablation_mode,
        g_rollback_rule,
        checkpoint_every,
        max_chunk_seconds,
        stop_after_epoch,
        device_arg="cpu",
        hardware_label="CPU",
        timeout_s=CPU_TIMEOUT_S,
    )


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
        (run_id, "pilot", prob, "gan", rb, 0, niters, "upstream", "upstream", niters, DEFAULT_CHUNK_SECONDS, None)
        for prob in ("lap1", "kle")
        for rb in ("rb", "norb")
    ]
    results = list(run_fit_chunk.starmap(pilot_specs))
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
    timeout=3600,
    block_network=False,
    volumes={str(OUTPUT): volume},
)
def orchestrate_benchmark(
    run_id: str = "pinn-gan-bench-v1",
    gpu_niters: int = 100,
    cpu_niters: int = 20,
) -> dict[str, Any]:
    """Verify upstream-vs-chunked resume parity and benchmark T4 vs L4 vs CPU speed."""
    _validate_run_id(run_id)
    volume.reload()
    marker = OUTPUT / run_id / "benchmark-complete.json"
    if marker.is_file():
        return json.loads(marker.read_text(encoding="utf-8"))

    parity_out = subprocess.check_output(
        [
            "bash",
            ENTRYPOINT,
            "--mode",
            "verify_resume_parity",
            "--output-dir",
            f"/tmp/{run_id}_parity",
        ],
        cwd=WORKDIR,
        text=True,
    )

    half_epochs = max(1, gpu_niters // 2)
    l4_c1_handle = run_fit_chunk.spawn(
        run_id, "bench_l4", "lap1", "gan", "rb", 0, gpu_niters,
        "upstream", "upstream", half_epochs, DEFAULT_CHUNK_SECONDS, half_epochs,
    )
    t4_c1_handle = run_fit_chunk_t4.spawn(
        run_id, "bench_t4", "lap1", "gan", "rb", 0, gpu_niters,
        "upstream", "upstream", half_epochs, DEFAULT_CHUNK_SECONDS, half_epochs,
    )
    cpu_handle = run_fit_chunk_cpu.spawn(
        run_id, "bench_cpu", "lap1", "gan", "rb", 0, cpu_niters,
        "upstream", "upstream", cpu_niters, None, None,
    )

    l4_chunk1 = l4_c1_handle.get()
    l4_c2_handle = (
        None
        if l4_chunk1["status"] == "complete"
        else run_fit_chunk.spawn(
            run_id, "bench_l4", "lap1", "gan", "rb", 0, gpu_niters,
            "upstream", "upstream", half_epochs, DEFAULT_CHUNK_SECONDS, None,
        )
    )

    t4_chunk1 = t4_c1_handle.get()
    t4_c2_handle = (
        None
        if t4_chunk1["status"] == "complete"
        else run_fit_chunk_t4.spawn(
            run_id, "bench_t4", "lap1", "gan", "rb", 0, gpu_niters,
            "upstream", "upstream", half_epochs, DEFAULT_CHUNK_SECONDS, None,
        )
    )

    l4_chunk2 = l4_chunk1 if l4_c2_handle is None else l4_c2_handle.get()
    t4_chunk2 = t4_chunk1 if t4_c2_handle is None else t4_c2_handle.get()
    cpu_res = cpu_handle.get()

    summary = {
        "run_id": run_id,
        "orchestrator_call_id": modal.current_function_call_id(),
        "gpu_niters": gpu_niters,
        "cpu_niters": cpu_niters,
        "verify_resume_parity_last_line": parity_out.strip().splitlines()[-1],
        "l4_50plus50": {"chunk1": l4_chunk1, "chunk2": l4_chunk2},
        "t4_50plus50": {"chunk1": t4_chunk1, "chunk2": t4_chunk2},
        "cpu_ref": cpu_res,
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
    g_rollback_rule: str = "upstream",
    gpu: str = "L4",
    checkpoint_every: int = DEFAULT_CHECKPOINT_EVERY,
    max_chunk_seconds: int = DEFAULT_CHUNK_SECONDS,
    budget_usd: float = 65.0,
) -> dict[str, Any]:
    """Run bounded multi-seed sweep across chunked resume rounds on L4 or T4."""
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
        (
            run_id,
            "sweep",
            prob,
            meth,
            rb,
            seed,
            None,
            ablation_mode,
            g_rollback_rule,
            checkpoint_every,
            max_chunk_seconds,
            None,
        )
        for prob in prob_list
        for meth in meth_list
        for rb in rb_list
        for seed in seed_list
    ]
    # Rough pre-flight check using 4.5h per RB fit and 0.4h per non-RB fit.
    est_hours = sum(4.5 if spec[4] == "rb" else 0.4 for spec in specs)
    check_sweep_budget(len(specs), gpu=gpu, estimated_gpu_hours=est_hours, budget_usd=budget_usd)

    worker = run_fit_chunk_t4 if gpu == "T4" else run_fit_chunk
    pending = list(specs)
    completed: dict[str, dict[str, Any]] = {}
    rounds = 0
    max_rounds = 12

    while pending and rounds < max_rounds:
        rounds += 1
        round_results = list(worker.starmap(pending))
        next_pending = []
        for spec, res in zip(pending, round_results):
            if res["status"] == "complete":
                completed[res["unit"]] = res
            else:
                next_pending.append(spec)
        pending = next_pending
        volume.commit()

    if pending:
        raise RuntimeError(
            f"Sweep stopped after {max_rounds} chunk rounds with {len(pending)} unfinished fits."
        )

    summary = {
        "run_id": run_id,
        "orchestrator_call_id": modal.current_function_call_id(),
        "gpu": gpu,
        "rounds": rounds,
        "n_fits": len(completed),
        "ablation_mode": ablation_mode,
        "g_rollback_rule": g_rollback_rule,
        "fits": [completed[k] for k in sorted(completed)],
    }
    try:
        _write_json_atomic(marker, summary)
    finally:
        volume.commit()
    return summary


@app.local_entrypoint()
def main(
    pilot: bool = False,
    benchmark: bool = False,
    sweep: bool = False,
    run_id: str = "",
    niters: int = 100,
    cpu_niters: int = 20,
    problems: str = "lap1,kle",
    methods: str = "gan,lsgan",
    rollbacks: str = "rb,norb",
    seeds: str = "0,1,2",
    ablation_mode: str = "upstream",
    g_rollback_rule: str = "upstream",
    gpu: str = "L4",
    budget_usd: float = 65.0,
) -> None:
    chosen = int(pilot) + int(benchmark) + int(sweep)
    if chosen != 1:
        raise SystemExit("Pass exactly one of --pilot, --benchmark, or --sweep.")
    if pilot:
        rid = run_id or "pinn-gan-pilot-v1"
        print(json.dumps(orchestrate_pilot.remote(run_id=rid, niters=niters), indent=2))
        return
    if benchmark:
        rid = run_id or "pinn-gan-bench-v1"
        print(
            json.dumps(
                orchestrate_benchmark.remote(
                    run_id=rid, gpu_niters=niters, cpu_niters=cpu_niters
                ),
                indent=2,
            )
        )
        return
    rid = run_id or "pinn-gan-sweep-v1"
    out = orchestrate_sweep.remote(
        run_id=rid,
        problems=problems,
        methods=methods,
        rollbacks=rollbacks,
        seeds=seeds,
        ablation_mode=ablation_mode,
        g_rollback_rule=g_rollback_rule,
        gpu=gpu,
        budget_usd=budget_usd,
    )
    print(json.dumps(out, indent=2))
