"""Epoch-level atomic checkpointing and chunked resume runner for PINN-GAN + NTK Rollback."""

from __future__ import annotations

import copy
import os
import time
from dataclasses import dataclass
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
    """Load an epoch checkpoint produced by this runner."""
    payload = torch.load(path, map_location="cpu", weights_only=False)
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


@dataclass
class _Sample:
    coords: tuple[torch.Tensor, torch.Tensor]
    inputs: torch.Tensor

    @classmethod
    def from_coords(cls, coords: tuple[torch.Tensor, torch.Tensor]) -> _Sample:
        return cls(coords, torch.cat(coords, dim=1))


@dataclass
class _SamplingState:
    inputs: torch.Tensor
    residual: torch.Tensor
    displacement: torch.Tensor
    loss_gap: float = 0.0


@dataclass
class _History:
    losses: dict[str, list[Any]]
    mses: dict[str, list[float]]


@dataclass
class _ResidualEvaluation:
    residual: torch.Tensor
    real_input: torch.Tensor
    fake_input: torch.Tensor
    alignment: torch.Tensor
    energy: torch.Tensor


def _search_discriminator(
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
    evaluate: Callable[[], _ResidualEvaluation],
    objective: Callable[[_ResidualEvaluation], torch.Tensor],
    steps: int,
    tolerance: float,
    rollback: bool,
    device: torch.device,
) -> tuple[torch.Tensor, int]:
    model.requires_grad_(True)
    lowest_alignment = evaluate().alignment.item()
    selected_step = 0
    selected_weights = copy.deepcopy(model.state_dict())
    loss_value = torch.zeros((), device=device)
    for step in range(1, steps + 1):
        loss = objective(evaluate())
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        loss_value = loss.detach()
        alignment = evaluate().alignment.item()
        if alignment < lowest_alignment - tolerance:
            lowest_alignment, selected_step = alignment, step
            if rollback:
                selected_weights = copy.deepcopy(model.state_dict())
        if rollback:
            # Discard the candidate weights, retaining Adam's updated moments.
            model.load_state_dict(selected_weights)
    return loss_value, selected_step


def _search_generator(
    model: nn.Module,
    discriminator: nn.Module,
    optimizer: torch.optim.Optimizer,
    evaluate: Callable[[], _ResidualEvaluation],
    objective: Callable[[torch.Tensor], torch.Tensor],
    steps: int,
    tolerance: float,
    rollback: bool,
    strict: bool,
    device: torch.device,
) -> tuple[torch.Tensor, int]:
    discriminator.requires_grad_(False)
    lowest_energy = evaluate().energy.item()
    selected_step = 0
    selected_weights = copy.deepcopy(model.state_dict())
    loss_value = torch.zeros((), device=device)
    for step in range(1, steps + 1):
        candidate = evaluate()
        optimizer.zero_grad()
        loss = objective(candidate.fake_input)
        loss.backward()
        optimizer.step()
        loss_value = loss.detach()
        candidate_energy = evaluate().energy.item()
        if candidate_energy < lowest_energy - tolerance:
            lowest_energy, selected_step = candidate_energy, step
            selected_weights = copy.deepcopy(model.state_dict())
    if rollback and (strict or selected_step >= 2):
        model.load_state_dict(selected_weights)
    return loss_value, selected_step


def _sample_mse(
    model: nn.Module,
    problem: Any,
    sample: _Sample,
    target: torch.Tensor | None = None,
) -> float:
    adjusted = problem.adjust(model(sample.inputs), *sample.coords)["pred"]
    if target is None:
        target = problem.get_solution(*sample.coords)
    return nn.functional.mse_loss(adjusted, target).item()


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

    validation = _Sample.from_coords(problem.get_grid())
    validation_target = problem.get_solution(*validation.coords)
    device = validation.coords[0].device
    sampling = _SamplingState(
        validation.inputs,
        torch.zeros_like(validation.coords[0]),
        torch.zeros_like(validation.inputs),
    )

    label_shape = (len(validation.inputs), 1)
    positive = torch.full(label_shape, 1, dtype=torch.float)
    negative = torch.full(label_shape, -1 if wgan else 0, dtype=torch.float)
    gen_opt = torch.optim.Adam(gen.parameters(), lr=g_lr, betas=tuple(g_betas))
    disc_opt = torch.optim.Adam(disc.parameters(), lr=d_lr, betas=tuple(d_betas))
    gen_lr = disc_lr = None
    if lr_schedule:
        gen_lr = torch.optim.lr_scheduler.StepLR(gen_opt, step_size=step_size, gamma=gamma)
        disc_lr = torch.optim.lr_scheduler.StepLR(disc_opt, step_size=step_size, gamma=gamma)

    history = _History(
        losses={key: [] for key in ("G", "D", "rKr_gamma", "residual_energy", "best_G_step", "best_D_step")},
        mses={key: [] for key in (("train", "val") if train_mse else ("val",))},
    )
    start_epoch = 0
    prior_elapsed_s = 0.0

    if resume and ckpt_path.is_file():
        snapshot = load_checkpoint(ckpt_path)
        for network, key in ((gen, "G_state"), (disc, "D_state")):
            network.load_state_dict({name: value.to(device) for name, value in snapshot[key].items()})
        gen_opt.load_state_dict(snapshot["optiG_state"])
        disc_opt.load_state_dict(snapshot["optiD_state"])
        for scheduler, key in ((gen_lr, "scheduler_G_state"), (disc_lr, "scheduler_D_state")):
            if scheduler is not None and snapshot.get(key) is not None:
                scheduler.load_state_dict(snapshot[key])
        sampling = _SamplingState(
            snapshot["grid_samp"].to(device),
            snapshot["residuals"].to(device),
            snapshot["residuals_delta"].to(device),
            float(snapshot["diff"]),
        )
        history = _History(snapshot["losses"], snapshot["mses"])
        start_epoch = int(snapshot["next_epoch"])
        prior_elapsed_s = float(snapshot.get("cumulative_elapsed_s", 0.0))
        if snapshot.get("np_rng_state") is not None:
            np.random.set_state(snapshot["np_rng_state"])
        if snapshot.get("torch_rng_state") is not None:
            torch.set_rng_state(snapshot["torch_rng_state"].cpu())
        if device.type == "cuda" and snapshot.get("cuda_rng_state") is not None:
            torch.cuda.set_rng_state(snapshot["cuda_rng_state"].cpu(), device)

    def adversarial_loss(prediction: torch.Tensor, label: torch.Tensor) -> torch.Tensor:
        if wgan:
            return torch.mean(label * prediction)
        return nn.functional.binary_cross_entropy(prediction, label)

    def discriminator_loss(observation: _ResidualEvaluation) -> torch.Tensor:
        observed = observation.real_input
        simulated = observation.fake_input.detach()
        if wgan:
            penalty = (
                calc_gp_fn(disc, observed, simulated, gp, cuda=False)
                if calc_gp_fn is not None
                else _calc_gp_fallback(disc, observed, simulated, gp)
            )
        else:
            penalty = torch.zeros(1, device=simulated.device)
        loss_fn = adversarial_loss if (wgan or gan) else nn.functional.mse_loss
        combined = loss_fn(disc(observed), positive) + loss_fn(disc(simulated), negative)
        # Preserve the original precedence when callers select multiple objectives.
        if lsgan:
            return combined / 4.0 + penalty
        if gan:
            return combined / 2.0 + penalty
        return -combined / 2.0 + omega * penalty

    def generator_loss(simulated: torch.Tensor) -> torch.Tensor:
        # Each selected objective consumes a discriminator forward, even if superseded.
        loss = None
        if wgan:
            loss = -adversarial_loss(disc(simulated), positive)
        if gan:
            loss = adversarial_loss(disc(simulated), positive)
        if lsgan:
            loss = nn.functional.mse_loss(disc(simulated), positive) / 2.0
        if loss is None:
            raise ValueError("Generator training requires a WGAN, GAN, or LSGAN objective")
        return loss

    def evaluate_sample(sample: _Sample, loss_gap: float) -> _ResidualEvaluation:
        equation = problem.get_equation if hard else problem.get_equation_soft
        residual = equation(gen(sample.inputs), *sample.coords)
        observed, simulated = torch.zeros_like(residual), residual
        if noise:
            noise_args = dict(mean=0.0, std=max(loss_gap, 0.0), size=residual.shape, device=residual.device)
            observed = observed + torch.normal(**noise_args)
            simulated = simulated + torch.normal(**noise_args)

        if compute_gamma_fn is None:
            name = "wgan" if wgan else ("gan" if gan else "lsgan")
            weighting, _, _ = compute_adversarial_gamma(simulated, disc, method=name)
        else:
            weighting, _, _ = compute_gamma_fn(simulated, disc, wgan=wgan, gan=gan, lsgan=lsgan)
        if compute_rKr_gamma_fn is None:
            gen.zero_grad(set_to_none=True)
            alignment = compute_ntk_directional_score(gen, residual, weighting)
        else:
            alignment = compute_rKr_gamma_fn(gen, residual, weighting)
        energy_value = 0.5 * torch.sum(residual.detach().reshape(-1) ** 2)
        return _ResidualEvaluation(residual, observed, simulated, alignment, energy_value)

    def checkpoint_payload(next_epoch: int, elapsed: float) -> dict[str, Any]:
        cuda_rng = torch.cuda.get_rng_state(device).cpu() if device.type == "cuda" else None
        return {
            "schema": CHECKPOINT_SCHEMA,
            "next_epoch": int(next_epoch),
            "target_epochs": int(niters),
            "g_rollback_rule": g_rollback_rule,
            "cumulative_elapsed_s": float(elapsed),
            "diff": sampling.loss_gap,
            "grid_samp": sampling.inputs,
            "residuals": sampling.residual,
            "residuals_delta": sampling.displacement,
            "G_state": gen.state_dict(),
            "D_state": disc.state_dict(),
            "optiG_state": gen_opt.state_dict(),
            "optiD_state": disc_opt.state_dict(),
            "scheduler_G_state": gen_lr.state_dict() if gen_lr is not None else None,
            "scheduler_D_state": disc_lr.state_dict() if disc_lr is not None else None,
            "losses": history.losses,
            "mses": history.mses,
            "np_rng_state": np.random.get_state(),
            "torch_rng_state": torch.get_rng_state().cpu(),
            "cuda_rng_state": cuda_rng,
        }

    chunk_start = time.perf_counter()
    next_epoch = start_epoch
    for epoch in range(start_epoch, niters):
        sample = _Sample.from_coords(
            problem.get_grid_sample(sampling.inputs, sampling.residual, sampling.displacement)
        )

        def evaluate() -> _ResidualEvaluation:
            return evaluate_sample(sample, sampling.loss_gap)

        disc_loss, disc_step = _search_discriminator(
            disc, disc_opt, evaluate, discriminator_loss, min(D_iters, search_D_steps),
            tol_D, ntk, device,
        )
        gen_loss, gen_step = _search_generator(
            gen, disc, gen_opt, evaluate, generator_loss, min(G_iters, search_G_steps),
            tol_G, energy, g_rollback_rule == "strict", device,
        )
        final = evaluate()
        sampling.inputs = sample.inputs.detach()
        sampling.residual = final.residual.detach()
        sampling.displacement = torch.zeros_like(sampling.inputs)
        if noise:
            sampling.loss_gap = gen_loss.item() - disc_loss.item()

        for key, value in (
            ("G", gen_loss.item()),
            ("D", disc_loss.item()),
            ("rKr_gamma", final.alignment.item()),
            ("residual_energy", final.energy.item()),
            ("best_G_step", gen_step),
            ("best_D_step", disc_step),
        ):
            history.losses[key].append(value)

        if gen_lr is not None and disc_lr is not None:
            gen_lr.step()
            disc_lr.step()
        if train_mse:
            history.mses["train"].append(_sample_mse(gen, problem, sample))
        history.mses["val"].append(_sample_mse(gen, problem, validation, validation_target))

        next_epoch = epoch + 1
        chunk_elapsed_s = time.perf_counter() - chunk_start

        hit_stop_epoch = stop_after_epoch is not None and next_epoch >= int(stop_after_epoch)
        hit_time_cap = max_chunk_seconds is not None and chunk_elapsed_s >= float(max_chunk_seconds)
        is_periodic = checkpoint_every > 0 and (next_epoch % int(checkpoint_every) == 0)
        is_final = next_epoch >= niters

        if hit_stop_epoch or hit_time_cap or is_periodic or is_final:
            save_checkpoint_atomic(
                ckpt_path,
                checkpoint_payload(next_epoch, prior_elapsed_s + chunk_elapsed_s),
            )

        if not is_final and (hit_stop_epoch or hit_time_cap):
            return {
                "status": "partial",
                "completed_epochs": next_epoch,
                "target_epochs": niters,
                "chunk_elapsed_s": float(chunk_elapsed_s),
                "cumulative_elapsed_s": float(prior_elapsed_s + chunk_elapsed_s),
                "checkpoint_path": str(ckpt_path),
                "mses": history.mses,
                "model": gen,
                "losses": history.losses,
            }

    total_chunk_elapsed_s = time.perf_counter() - chunk_start
    cumulative_elapsed_s = float(prior_elapsed_s + total_chunk_elapsed_s)

    if config is not None and write_config_fn is not None:
        write_config_fn(config, str(out_dir / "config.yaml"))
    final_generator = {
        "generator_state_dict": _to_cpu_tree(gen.state_dict()),
        "torch_version": str(torch.__version__),
        "config": config,
    }
    torch.save(final_generator, out_dir / "generator_final.pt")
    if save_arrays_fn is not None:
        save_arrays_fn(history.mses, history.losses, str(out_dir))
    else:
        _save_arrays_fallback(history.mses, history.losses, out_dir)

    return {
        "status": "complete",
        "completed_epochs": next_epoch,
        "target_epochs": niters,
        "chunk_elapsed_s": float(total_chunk_elapsed_s),
        "cumulative_elapsed_s": cumulative_elapsed_s,
        "checkpoint_path": str(ckpt_path),
        "mses": history.mses,
        "model": gen,
        "losses": history.losses,
    }
