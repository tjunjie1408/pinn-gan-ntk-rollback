# PINN-GAN + NTK Rollback (`arXiv:2605.15959v2`)

Independent reproduction and code-level audit of *When and Why Adversarial Training Improves PINNs: A Neural Tangent Kernel Perspective* ([arXiv:2605.15959v2](https://arxiv.org/abs/2605.15959v2)), focused on **Table 2, page 9** across five PDE benchmarks (`Poisson`, `Laplace`, `Viscous Burgers`, `Reaction-Diffusion`, and `Klein-Gordon`).

## Upstream Pin & Licensing Hygiene

- **Official Repository:** [`realcrane/PINN-GAN`](https://github.com/realcrane/PINN-GAN)
- **Pinned Commit:** `081527f087b8228c4d2ebc8d17f5775f5f9911c6`
- **Licensing Note:** At the pinned commit, `realcrane/PINN-GAN` does not ship a license file. Consequently, no upstream source files or `.npy` artifacts are copied or tracked in this repository; `data/fetch.sh` clones the pinned commit into gitignored `data/upstream/PINN-GAN` only at build/setup time. Only original audit scripts, analytical PDE reference checks, Modal wrappers, and unit tests reside in git.

## Claim Scope & Published Single-Seed Targets (Table 2, Page 9)

Authors report single-run validation/training MSE values (`seed = 0`, `modelseed = 0`) showing that adding NTK discriminator rollback and generator energy rollback improves GAN and LSGAN PINNs across all five equations:

| PDE Key | Table 2 Equation | Iterations | LSGAN (no RB -> RB) | GAN (no RB -> RB) |
|---|---|---:|---:|---:|
| `pos` | Poisson | 3,000 | `1.02e-8` -> `5.86e-13` | `4.80e-7` -> `8.43e-12` |
| `lap1` | Laplace | 3,000 | `5.86e-10` -> `3.49e-12` | `8.12e-6` -> `2.39e-11` |
| `burv` | Viscous Burgers | 3,300 | `2.35e-2` -> `4.34e-5` | `6.48e-4` -> `2.57e-6` |
| `rea` | Reaction-Diffusion | 4,500 | `8.16e-7` -> `1.18e-9` | `9.81e-8` -> `1.40e-13` |
| `kle` | Klein-Gordon | 4,000 | `3.91e-3` -> `5.45e-5` | `1.65e-2` -> `4.75e-10` |

## Static Audit Summary (Verified Pre-GPU)

Inspection of pinned upstream source (`denn/algos_NTK.py`, `denn/pde_problems.py`, `run_experiment.py`, and `denn/config/*.yaml`) established six audit items documented in [NOTES.md](./NOTES.md):
1. **Generator rollback off-by-one (`best_G_step > 1`):** `denn/algos_NTK.py` restores `best_G_state` only when `best_G_step > 1`, so `best_G_step` in `{0, 1}` leaves the final inner iterate active even if earlier states had lower residual energy.
2. **20x Inner-Step Confounder:** `--disable-rollback` in `run_experiment.py` simultaneously disables NTK/energy checks AND lowers `G_iters` and `D_iters` from `20` to `1`.
3. **Discriminator Immediate Rollback:** During `D` search, `D.load_state_dict(best_D_state)` runs on every step `i` without resetting `optiD` Adam moments.
4. **`BurgersViscous.get_solution` Signature Mismatch:** Upstream `train_mse` evaluates perturbed collocation coordinates while `BurgersViscous.get_solution(x, t)` recomputes the FFT reference on the unperturbed grid.
5. **Table 5 vs YAML Config Mismatches:** `burv` YAML uses `65x65` (`nx=64, nt=64`) rather than Table 5's `32x32`; `rea` YAML sets `step_size: 25` (Table 5 says `10`) and `pos` sets `step_size: 10` (Table 5 says `9`).
6. **`lap1` vs `lap2` Mapping & Discriminator Difference:** Table 2 "Laplace" matches `lap1_*` logs (`lap2` belongs to Appendix H.3.3); GAN configs use `spectral_norm=true, residual=true, regress=false` whereas LSGAN configs use `spectral_norm=false, residual=false, regress=true`.

## Current Status

- **Offline scaffold & tests:** Verified locally (`pytest` analytical PDE, NTK matrix-free parity, and rollback selector tests).
- **Modal GPU L4 pilot & multi-seed sweep:** **NOT RUN** (waiting on pilot dispatch).

## Commands

```bash
# 1. Fetch pinned upstream repository at build time (gitignored)
bash data/fetch.sh

# 2. Run strictly offline analytical & NTK parity self-checks
bash claims/pinn_gan_table2/run.sh

# 3. Run unit tests
pytest tests -v

# 4. Run detached Modal L4 timing pilot (once ready)
modal run --detach modal_app.py --pilot --niters 100
```
