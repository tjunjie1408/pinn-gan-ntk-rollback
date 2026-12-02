"""Epoch-level atomic checkpointing and chunked resume runner for PINN-GAN + NTK Rollback."""

from __future__ import annotations

import copy
import os
import time
from pathlib import Path
from typing import Any, Callable

import numpy as np
import torch
import torch.nn as nn

from pde_reference import compute_adversarial_gamma, compute_ntk_directional_score

CHECKPOINT_SCHEMA = "pinn_gan_ckpt/v1"


def _to_cpu_tree(obj: Any) -> Any:
    """Recursively detach and move tensors inside nested dicts/lists to CPU."""
    if isinstance(obj, torch.Tensor):
        return obj.detach().cpu().clone()
    if isinstance(obj, dict):
        return {k: _to_cpu_tree(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_to_cpu_tree(v) for v in obj]
    if isinstance(obj, tuple):
        return tuple(_to_cpu_tree(v) for v in obj)
    return copy.deepcopy(obj)


def save_checkpoint_atomic(path: Path, payload: dict[str, Any]) -> None:
    """Persist checkpoint payload atomically via temp file replacement."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".ckpt.tmp")
    try:
        torch.save(_to_cpu_tree(payload), tmp)
        os.replace(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)


def load_checkpoint(path: Path) -> dict[str, Any]:
    """Load and validate an epoch checkpoint payload on CPU."""
    payload = torch.load(path, map_location="cpu")
    if not isinstance(payload, dict) or payload.get("schema") != CHECKPOINT_SCHEMA:
        raise RuntimeError(
            f"Unsupported checkpoint schema at {path}: {payload.get('schema')!r}"
        )
    return payload


def _calc_gp_fallback(
    disc: nn.Module, real_data: torch.Tensor, generated_data: torch.Tensor, gp_lambda: float
) -> torch.Tensor:
    batch_size = real_data.size(0)
    alpha = torch.rand(batch_size, 1, device=real_data.device, dtype=real_data.dtype)
    alpha = alpha.expand(real_data.size())
    interpolates = (alpha * real_data + (1.0 - alpha) * generated_data).requires_grad_(True)
    disc_interp = disc(interpolates)
    grads = torch.autograd.grad(
        outputs=disc_interp,
        inputs=interpolates,
        grad_outputs=torch.ones_like(disc_interp),
        create_graph=True,
        retain_graph=True,
        only_inputs=True,
    )[0]
    grads = grads.reshape(batch_size, -1)
    return ((grads.norm(2, dim=1) - 1.0) ** 2).mean() * gp_lambda


def _save_arrays_fallback(
    mses: dict[str, list[float]], losses: dict[str, list[Any]], dirname: Path
) -> None:
    mse_names = {"train": "train_mse.npy", "val": "val_mse.npy"}
    loss_names = {
        "G": "G_loss.npy",
        "D": "D_loss.npy",
        "rKr_gamma": "rKr_gamma_loss.npy",
        "residual_energy": "residual_energy_loss.npy",
        "best_G_step": "best_G_step.npy",
        "best_D_step": "best_D_step.npy",
    }
    for key, values in mses.items():
        np.save(dirname / mse_names.get(key, f"{key}_mse.npy"), np.asarray(values))
    for key, values in losses.items():
        np.save(dirname / loss_names.get(key, f"{key}_loss.npy"), np.asarray(values))


def run_checkpointed_training(
    gen: nn.Module,
    disc: nn.Module,
    problem: Any,
    *,
    niters: int = 100,
    g_lr: float = 1e-3,
    g_betas: tuple[float, float] = (0.0, 0.9),
    d_lr: float = 1e-3,
    d_betas: tuple[float, float] = (0.0, 0.9),
    lr_schedule: bool = True,
    gamma: float = 0.999,
    step_size: int = 15,
    noise: bool = False,
    G_iters: int = 100,
    D_iters: int = 100,
    omega: float = 1.0,
    search_G_steps: int = 100,
    search_D_steps: int = 100,
    tol_G: float = 1e-12,
    tol_D: float = 1e-10,
    wgan: bool = True,
    gan: bool = True,
    lsgan: bool = True,
    gp: float = 0.1,
    train_mse: bool = True,
    hard: bool = True,
    ntk: bool = True,
    energy: bool = True,
    g_rollback_rule: str = "upstream",
    dirname: str | Path = "outputs/pinn_gan_run",
    config: dict[str, Any] | None = None,
    checkpoint_every: int = 250,
    max_chunk_seconds: float | None = None,
    resume: bool = True,
    stop_after_epoch: int | None = None,
    compute_gamma_fn: Callable[..., Any] | None = None,
    compute_rKr_gamma_fn: Callable[..., Any] | None = None,
    calc_gp_fn: Callable[..., Any] | None = None,
    save_arrays_fn: Callable[..., Any] | None = None,
    write_config_fn: Callable[..., Any] | None = None,
) -> dict[str, Any]:
    """Run adversarial PINN training with exact epoch-boundary resume support."""
    if g_rollback_rule not in ("upstream", "strict"):
        raise ValueError(f"Unsupported g_rollback_rule {g_rollback_rule!r}")

    out_dir = Path(dirname).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    ckpt_path = out_dir / "last.ckpt"

    x, y = problem.get_grid()
    grid = torch.cat((x, y), 1)
    soln = problem.get_solution(x, y)
    device = x.device

    grid_samp = grid
    residuals = torch.zeros_like(x)
    residuals_delta = torch.zeros_like(grid_samp)

    real_label = 1
    fake_label = -1 if wgan else 0
    real_labels = torch.full((len(grid),), real_label, dtype=torch.float).reshape(-1, 1)
    fake_labels = torch.full((len(grid),), fake_label, dtype=torch.float).reshape(-1, 1)

    diff = 0.0
    optiG = torch.optim.Adam(gen.parameters(), lr=g_lr, betas=tuple(g_betas))
    optiD = torch.optim.Adam(disc.parameters(), lr=d_lr, betas=tuple(d_betas))
    lr_scheduler_G = (
        torch.optim.lr_scheduler.StepLR(optiG, step_size=step_size, gamma=gamma)
        if lr_schedule
        else None
    )
    lr_scheduler_D = (
        torch.optim.lr_scheduler.StepLR(optiD, step_size=step_size, gamma=gamma)
        if lr_schedule
        else None
    )

    mse = nn.MSELoss()
    bce = nn.BCELoss()
    wass = lambda y_true, y_pred: torch.mean(y_true * y_pred)
    criterion = wass if wgan else bce

    losses: dict[str, list[Any]] = {
        "G": [],
        "D": [],
        "rKr_gamma": [],
        "residual_energy": [],
        "best_G_step": [],
        "best_D_step": [],
    }
    mses: dict[str, list[float]] = {"train": [], "val": []} if train_mse else {"val": []}
    start_epoch = 0
    prior_elapsed_s = 0.0

    if resume and ckpt_path.is_file():
        ckpt = load_checkpoint(ckpt_path)
        gen.load_state_dict({k: v.to(device) for k, v in ckpt["G_state"].items()})
        disc.load_state_dict({k: v.to(device) for k, v in ckpt["D_state"].items()})
        optiG.load_state_dict(ckpt["optiG_state"])
        optiD.load_state_dict(ckpt["optiD_state"])
        if lr_scheduler_G is not None and ckpt.get("scheduler_G_state") is not None:
            lr_scheduler_G.load_state_dict(ckpt["scheduler_G_state"])
        if lr_scheduler_D is not None and ckpt.get("scheduler_D_state") is not None:
            lr_scheduler_D.load_state_dict(ckpt["scheduler_D_state"])
        diff = float(ckpt["diff"])
        grid_samp = ckpt["grid_samp"].to(device)
        residuals = ckpt["residuals"].to(device)
        residuals_delta = ckpt["residuals_delta"].to(device)
        losses = ckpt["losses"]
        mses = ckpt["mses"]
        start_epoch = int(ckpt["next_epoch"])
        prior_elapsed_s = float(ckpt.get("cumulative_elapsed_s", 0.0))
        if ckpt.get("np_rng_state") is not None:
            np.random.set_state(ckpt["np_rng_state"])
        if ckpt.get("torch_rng_state") is not None:
            torch.set_rng_state(ckpt["torch_rng_state"].cpu())
        if device.type == "cuda" and ckpt.get("cuda_rng_state") is not None:
            torch.cuda.set_rng_state(ckpt["cuda_rng_state"].cpu(), device)

    def _compute_gamma(fake_in: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        if compute_gamma_fn is not None:
            return compute_gamma_fn(fake_in, disc, wgan=wgan, gan=gan, lsgan=lsgan)
        m_name = "wgan" if wgan else ("gan" if gan else "lsgan")
        return compute_adversarial_gamma(fake_in, disc, method=m_name)

    def _compute_rkr(res_in: torch.Tensor, gamma_in: torch.Tensor) -> torch.Tensor:
        if compute_rKr_gamma_fn is not None:
            return compute_rKr_gamma_fn(gen, res_in, gamma_in)
        gen.zero_grad(set_to_none=True)
        return compute_ntk_directional_score(gen, res_in, gamma_in)

    def _make_fixed_epoch_set() -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        xs_local, ys_local = problem.get_grid_sample(grid_samp, residuals, residuals_delta)
        grid_samp_local = torch.cat((xs_local, ys_local), 1)
        return xs_local, ys_local, grid_samp_local

    def _evaluate_state(
        grid_samp_local: torch.Tensor, xs_local: torch.Tensor, ys_local: torch.Tensor
    ) -> dict[str, Any]:
        pred_local = gen(grid_samp_local)
        if hard:
            residuals_local = problem.get_equation(pred_local, xs_local, ys_local)
        else:
            residuals_local = problem.get_equation_soft(pred_local, xs_local, ys_local)

        if noise:
            std = max(diff, 0.0)
            real_local = torch.zeros_like(residuals_local) + torch.normal(
                mean=0.0, std=std, size=residuals_local.shape, device=residuals_local.device
            )
            fake_local = residuals_local + torch.normal(
                mean=0.0, std=std, size=residuals_local.shape, device=residuals_local.device
            )
        else:
            real_local = torch.zeros_like(residuals_local)
            fake_local = residuals_local

        gamma_vec_local, _, _ = _compute_gamma(fake_local)
        rkr_gamma_local = _compute_rkr(residuals_local, gamma_vec_local)
        residual_vec_local = residuals_local.detach().reshape(-1)
        residual_energy_local = 0.5 * torch.sum(residual_vec_local**2)
        return {
            "pred": pred_local,
            "residuals": residuals_local,
            "real": real_local,
            "fake": fake_local,
            "gamma_vec": gamma_vec_local,
            "rKr_gamma": rkr_gamma_local,
            "residual_energy": residual_energy_local,
        }

    def _persist_epoch(next_epoch: int, chunk_elapsed_s: float) -> None:
        cuda_rng = (
            torch.cuda.get_rng_state(device).cpu() if device.type == "cuda" else None
        )
        payload = {
            "schema": CHECKPOINT_SCHEMA,
            "next_epoch": int(next_epoch),
            "target_epochs": int(niters),
            "g_rollback_rule": g_rollback_rule,
            "cumulative_elapsed_s": float(prior_elapsed_s + chunk_elapsed_s),
            "diff": float(diff),
            "grid_samp": grid_samp,
            "residuals": residuals,
            "residuals_delta": residuals_delta,
            "G_state": gen.state_dict(),
            "D_state": disc.state_dict(),
            "optiG_state": optiG.state_dict(),
            "optiD_state": optiD.state_dict(),
            "scheduler_G_state": lr_scheduler_G.state_dict() if lr_scheduler_G else None,
            "scheduler_D_state": lr_scheduler_D.state_dict() if lr_scheduler_D else None,
            "losses": losses,
            "mses": mses,
            "np_rng_state": np.random.get_state(),
            "torch_rng_state": torch.get_rng_state().cpu(),
            "cuda_rng_state": cuda_rng,
        }
        save_checkpoint_atomic(ckpt_path, payload)

    chunk_start = time.perf_counter()
    next_epoch = start_epoch
    for epoch in range(start_epoch, niters):
        xs_eval, ys_eval, eval_grid_samp = _make_fixed_epoch_set()
        for p in disc.parameters():
            p.requires_grad = True

        eval_init_D = _evaluate_state(eval_grid_samp, xs_eval, ys_eval)
        best_D_score = eval_init_D["rKr_gamma"].item()
        best_D_step = 0
        best_D_state = copy.deepcopy(disc.state_dict())

        actual_D_iters = min(D_iters, search_D_steps)
        d_loss = torch.tensor(0.0, device=grid.device)

        for i in range(actual_D_iters):
            eval_for_D = _evaluate_state(eval_grid_samp, xs_eval, ys_eval)
            real = eval_for_D["real"]
            fake = eval_for_D["fake"]

            if wgan:
                if calc_gp_fn is not None:
                    norm_penalty = calc_gp_fn(disc, real, fake.detach(), gp, cuda=False)
                else:
                    norm_penalty = _calc_gp_fallback(disc, real, fake.detach(), gp)
            else:
                norm_penalty = torch.zeros(1, device=fake.device)

            if wgan or gan:
                real_loss = criterion(disc(real), real_labels)
                fake_loss = criterion(disc(fake.detach()), fake_labels)
            else:
                real_loss = mse(disc(real), real_labels)
                fake_loss = mse(disc(fake.detach()), fake_labels)

            optiD.zero_grad()
            if wgan:
                d_loss = -(real_loss + fake_loss) / 2.0 + omega * norm_penalty
            if gan:
                d_loss = (real_loss + fake_loss) / 2.0 + norm_penalty
            if lsgan:
                d_loss = (real_loss + fake_loss) / 4.0 + norm_penalty
            d_loss.backward()
            optiD.step()

            eval_after_D = _evaluate_state(eval_grid_samp, xs_eval, ys_eval)
            score_after_D = eval_after_D["rKr_gamma"].item()
            if ntk:
                if score_after_D < best_D_score - tol_D:
                    best_D_score = score_after_D
                    best_D_step = i + 1
                    best_D_state = copy.deepcopy(disc.state_dict())
                disc.load_state_dict(best_D_state)
            else:
                if score_after_D < best_D_score - tol_D:
                    best_D_score = score_after_D
                    best_D_step = i + 1

        for p in disc.parameters():
            p.requires_grad = False

        eval_init_G = _evaluate_state(eval_grid_samp, xs_eval, ys_eval)
        best_G_energy = eval_init_G["residual_energy"].item()
        best_G_step = 0
        best_G_state = copy.deepcopy(gen.state_dict())

        actual_G_iters = min(G_iters, search_G_steps)
        g_loss = torch.tensor(0.0, device=grid.device)

        for i in range(actual_G_iters):
            eval_for_G = _evaluate_state(eval_grid_samp, xs_eval, ys_eval)
            fake = eval_for_G["fake"]

            optiG.zero_grad()
            if wgan:
                g_loss = -criterion(disc(fake), real_labels)
            if gan:
                g_loss = criterion(disc(fake), real_labels)
            if lsgan:
                g_loss = mse(disc(fake), real_labels) / 2.0
            g_loss.backward()
            optiG.step()

            eval_after_G = _evaluate_state(eval_grid_samp, xs_eval, ys_eval)
            energy_after_G = eval_after_G["residual_energy"].item()
            if energy_after_G < best_G_energy - tol_G:
                best_G_energy = energy_after_G
                best_G_step = i + 1
                best_G_state = copy.deepcopy(gen.state_dict())

        if energy:
            if g_rollback_rule == "strict":
                gen.load_state_dict(best_G_state)
            elif best_G_step > 1:
                gen.load_state_dict(best_G_state)

        eval_final = _evaluate_state(eval_grid_samp, xs_eval, ys_eval)
        residuals = eval_final["residuals"].detach()
        final_rkr = eval_final["rKr_gamma"]
        final_energy = eval_final["residual_energy"]
        grid_samp = eval_grid_samp.detach()
        residuals_delta = torch.zeros_like(grid_samp)

        if noise:
            diff = g_loss.item() - d_loss.item()

        losses["G"].append(g_loss.item())
        losses["D"].append(d_loss.item())
        losses["rKr_gamma"].append(final_rkr.item())
        losses["residual_energy"].append(final_energy.item())
        losses["best_G_step"].append(best_G_step)
        losses["best_D_step"].append(best_D_step)

        if lr_scheduler_G is not None and lr_scheduler_D is not None:
            lr_scheduler_G.step()
            lr_scheduler_D.step()

        if train_mse:
            pred_train = gen(eval_grid_samp)
            pred_train_adj = problem.adjust(pred_train, xs_eval, ys_eval)["pred"]
            sol_train = problem.get_solution(xs_eval, ys_eval)
            mses["train"].append(mse(pred_train_adj, sol_train).item())

        val_pred = gen(grid)
        val_pred_adj = problem.adjust(val_pred, x, y)["pred"]
        mses["val"].append(mse(val_pred_adj, soln).item())

        next_epoch = epoch + 1
        chunk_elapsed_s = time.perf_counter() - chunk_start

        hit_stop_epoch = stop_after_epoch is not None and next_epoch >= int(stop_after_epoch)
        hit_time_cap = max_chunk_seconds is not None and chunk_elapsed_s >= float(max_chunk_seconds)
        is_periodic = checkpoint_every > 0 and (next_epoch % int(checkpoint_every) == 0)
        is_final = next_epoch >= niters

        if hit_stop_epoch or hit_time_cap or is_periodic or is_final:
            _persist_epoch(next_epoch, chunk_elapsed_s)

        if not is_final and (hit_stop_epoch or hit_time_cap):
            return {
                "status": "partial",
                "completed_epochs": next_epoch,
                "target_epochs": niters,
                "chunk_elapsed_s": float(chunk_elapsed_s),
                "cumulative_elapsed_s": float(prior_elapsed_s + chunk_elapsed_s),
                "checkpoint_path": str(ckpt_path),
                "mses": mses,
                "model": gen,
                "losses": losses,
            }

    total_chunk_elapsed_s = time.perf_counter() - chunk_start
    cumulative_elapsed_s = float(prior_elapsed_s + total_chunk_elapsed_s)

    if config is not None and write_config_fn is not None:
        write_config_fn(config, str(out_dir / "config.yaml"))
    torch.save(
        {
            "generator_state_dict": _to_cpu_tree(gen.state_dict()),
            "config": config,
            "torch_version": str(torch.__version__),
        },
        out_dir / "generator_final.pt",
    )
    if save_arrays_fn is not None:
        save_arrays_fn(mses, losses, str(out_dir))
    else:
        _save_arrays_fallback(mses, losses, out_dir)

    return {
        "status": "complete",
        "completed_epochs": next_epoch,
        "target_epochs": niters,
        "chunk_elapsed_s": float(total_chunk_elapsed_s),
        "cumulative_elapsed_s": cumulative_elapsed_s,
        "checkpoint_path": str(ckpt_path),
        "mses": mses,
        "model": gen,
        "losses": losses,
    }
