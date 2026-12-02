# PINN-GAN + NTK Rollback (`arXiv:2605.15959v2`)

Independent reproduction and code-level audit of *When and Why Adversarial Training Improves PINNs: A Neural Tangent Kernel Perspective* ([arXiv:2605.15959v2](https://arxiv.org/abs/2605.15959v2)), focused on **Table 2, page 9** with multi-seed GPU evaluation on Laplace (`lap1`) and Klein-Gordon (`kle`).

## Verdict & Key Findings (`inconclusive`)

Across 24 NVIDIA T4 fits (`seeds 0, 1, 2`; `lap1` at 3,000 epochs, `kle` at 4,000 epochs; Modal app `ap-HQrRSNW8RpmCxtHhS8L3tX`; `35.18 GPU-h`; `$25.46` billed):

| Arm (`PDE / Method`) | Paper `seed=0` (`no-RB -> RB`) | Measured `no-RB` (Geom Mean, `n=3`) | Measured `RB` (Geom Mean, `n=3`) | Paired Ratio `no-RB / RB` (`min–max`) | Silent G-Rollback Miss Rate (`best_G_step <= 1`) | Arm Outcome |
|---|---:|---:|---:|---:|---:|---|
| `lap1 / LSGAN` | `5.86e-10 -> 3.49e-12` | `1.23e-8` | `4.32e-12` | `124.5x–16,839x` | `10.6%` (`8.0%–14.7%`) | Pass (`3/3`, confounded) |
| `lap1 / GAN` | `8.12e-6 -> 2.39e-11` | `7.19e-5` | `1.00e-11` | `5.47e5x–1.85e8x` | `11.4%` (`10.5%–12.2%`) | Pass (`3/3`, confounded) |
| `kle / LSGAN` | `3.91e-3 -> 5.45e-5` | `5.28e-3` | `1.18e-3` | **`0.40x–22.59x`** | **`57.5%`** (`54.7%–59.7%`) | **Fail** (`seed=2` RB `2.50x` worse) |
| `kle / GAN` | `1.65e-2 -> 4.75e-10` | `1.55e-2` | `9.57e-10` | `6.21e6x–7.68e7x` | `24.1%` (`21.4%–28.4%`) | Pass (`3/3`, confounded) |

- **Why `inconclusive`:** All four `seed=0` no-RB baselines reproduce Table 2 precisely, and three arms gain 2–8 orders of magnitude with non-overlapping spreads, **but** (1) `kle/LSGAN` overlaps `no-RB` and degrades on `seed=2` (`3.92e-3` vs `1.56e-3`, residual MSE `1.78`) while missing generator rollback in `54.7%–59.7%` of epochs via upstream `if best_G_step > 1:`, (2) upstream `--disable-rollback` confounds rollback with a `20x` inner-iteration reduction (`1/1` vs `20/20`), and (3) `pos`, `burv`, and `rea` remain unrun.
- **Reports, Results & Figures:**
  - [Full Audit Report (`PAPER_REPORT.md`)](PAPER_REPORT.md) · [Reading & Audit Notes (`NOTES.md`)](NOTES.md) · [Results JSON](claims/pinn_gan_table2/results.json)
  - [MSE Comparison Figure](figures/pinn_gan_table2_mse_comparison.png) ([Per-Fit CSV](figures/pinn_gan_table2_per_fit.csv), [Summary CSV](figures/pinn_gan_table2_summary.csv))
  - [Rollback Diagnostics Figure](figures/pinn_gan_rollback_diagnostics.png) ([Trajectories CSV](figures/pinn_gan_training_trajectories.csv))

## Upstream Pin & Licensing Hygiene

- **Official Repository:** [`realcrane/PINN-GAN`](https://github.com/realcrane/PINN-GAN) @ `081527f087b8228c4d2ebc8d17f5775f5f9911c6`
- **Licensing Note:** No license file ships at the pinned upstream commit, so zero upstream source files or `.npy` curves reside in git; `data/fetch.sh` clones the pinned commit into gitignored `data/upstream/PINN-GAN` at setup time.

## Commands (Offline Verification & Plotting)

```bash
# 1. Setup once with network access
python -m pip install -r env/requirements.txt
bash data/fetch.sh

# 2. Run offline unit suite, self-checks, and reproducible plotting
python -m pytest -v tests
bash claims/pinn_gan_table2/run.sh --mode self_check
python plot_pinn_gan_table2.py
```
