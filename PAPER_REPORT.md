# Reproduction Audit Report: PINN-GAN + NTK Rollback (`arXiv:2605.15959v2`)

**Paper:** Cao, So, Wang, Wang, [*When and Why Adversarial Training Improves PINNs: A Neural Tangent Kernel Perspective*](https://arxiv.org/abs/2605.15959v2)  
**Upstream Repository:** [`realcrane/PINN-GAN`](https://github.com/realcrane/PINN-GAN) @ `081527f087b8228c4d2ebc8d17f5775f5f9911c6` (zero upstream source files vendored; cloned at build time via `data/fetch.sh`)  
**Target Claim:** **Table 2 (Page 9)** — NTK-guided discriminator rollback plus residual-energy generator rollback vs adversarial baseline (`no-RB`) for GAN and LSGAN PINNs  
**Audit Verdict:** **`inconclusive`** (`scale: reduced`, `lap1` and `kle` over seeds `0, 1, 2`; `24` primary T4 fits + `18` C1 causal-ablation T4 fits = `42` fits total)

---

## 1. Executive Summary

We executed a 24-fit multi-seed (`0, 1, 2`) reproduction and independent audit of Table 2 across Laplace (`lap1`, `3,000` epochs) and Klein-Gordon (`kle`, `4,000` epochs) on NVIDIA T4 GPUs (`ap-HQrRSNW8RpmCxtHhS8L3tX`, `35.181024 GPU-hours`, `$25.46292532` recorded billing). Three of four tested `(PDE, method)` arms—**Laplace LSGAN** (`124.5x–16,839x` improvement), **Laplace GAN** (`5.47e5x–1.85e8x`), and **Klein-Gordon GAN** (`6.21e6x–7.68e7x`)—reproduced multi-order-of-magnitude validation MSE reductions across all three seeds with non-overlapping spreads, while matching all four published `seed=0` non-rollback baselines.

However, **Klein-Gordon LSGAN** failed multi-seed stability: seed-2 RB (`val_solution_mse = 3.917e-3`) degraded **`2.50x` worse** than seed-2 `no-RB` (`1.564e-3`) while its PDE residual MSE jumped to `1.781`, causing RB and `no-RB` seed distributions to overlap (`geom_mean = 1.177e-3` vs `5.276e-3`). Rollback telemetry traced directly to our static code audit confirms that `kle/LSGAN RB` suffered silent generator rollback omissions (`best_G_step in {0, 1}` under upstream `if best_G_step > 1:`) in **`54.7%–59.7%`** of all `4,000` epochs. The primary sweep compares unequal inner-step budgets. The Table 2 verdict remains **`inconclusive`** given the instability and the three unrun PDEs (`pos`, `burv`, `rea`).

[Appendix H.3.3](https://arxiv.org/html/2605.15959v2#A8.SS3.SSS3) (pp. 68–70, Figs. 10–11) reports matched 20:20 comparisons. The bundled final validation MSE is 2.07e-8 without rollback and 4.75e-10 with rollback for kle/GAN, consistent with our matched-budget finding. For lap2/LSGAN it is 3.96e-5 without rollback and 1.93e-12 with rollback. The Laplace case uses the boundary conditions in Appendix H.3.1, a distinct configuration from our lap1 sweep. H.3.3 omits lap1 and kle/LSGAN.

To separate step-count effects from genuine rollback utility, we ran **18 additional T4 causal-ablation fits** (`$34.25516004`; cumulative Modal spend `$60.26563195`). At a matched `20/20` inner-step budget without rollback, `lap1/LSGAN` (`5.122e-13`) beats `RB` by `8.43x`, `kle/LSGAN` (`3.775e-4`) beats `RB` by `3.12x` and eliminates seed-2's `1.78` residual explosion, and `lap1/GAN` improves `2.97e6x` over `1/1 no-RB` (leaving only `2.41x` to rollback). `kle/GAN` is the only arm where rollback adds a large matched-budget gain (`1,270x` geometric-mean gain over `20/20`, rescuing seed 1 from `1.65e-2` collapse), while on `lap1/GAN` rollback adds a smaller `2.41x` improvement. Meanwhile, fixing upstream `if best_G_step > 1:` to strict monotonic rollback (`best_G_step >= 0`) freezes optimization (`best_G_step = 0` in `78.7%–99.9%` of epochs), collapsing both `kle/LSGAN` (`1.82e-2`) and `lap1/GAN` (`8.33e-7`).

---

## 2. Offline Verification & Pre-Sweep Controls

1. **Analytical PDE & Matrix-Free NTK Parity ([`tests/test_pinn_gan_audit.py`](tests/test_pinn_gan_audit.py)):** Closed-form PDE residuals across `pos`, `lap1`, `rea`, and `kle` matched `< 2e-15`; matrix-free `compute_ntk_directional_score` agreed with explicit Jacobian construction to `< 1e-11` (`float64`); finite-difference checks validated adversarial residual weights $\gamma(r)$.
2. **Upstream Curve & Exact Chunked Resume Parity:** `audit_upstream_curves` confirmed `20/20` bundled `.npy` runs match Table 2 within tolerance. Continuous upstream training vs chunked checkpoint resume (`2+2` on CPU via `--mode verify_resume_parity`, and `50+50` vs `100` continuous on L4) achieved **`0.0`** parameter and MSE drift.
3. **Cross-Hardware Benchmark (`pinn-gan-bench-v1`):** With peak CUDA allocation at `196–248 MiB`, NVIDIA T4 ran `100` epochs of `lap1/gan/rb` in `293.69 s` vs NVIDIA L4 `400.31 s` (`1.363x` faster, `42.6%` lower per-fit cost), motivating T4 selection for the 24-fit sweep.

---

## 3. Quantitative Table 2 Reproduction Results (`pinn-gan-sweep-t4-v1`)

All metrics are computed offline from [`claims/pinn_gan_table2/results.json`](claims/pinn_gan_table2/results.json) and committed CSVs ([per-fit](figures/pinn_gan_table2_per_fit.csv), [summary](figures/pinn_gan_table2_summary.csv)).

| Problem & Method | Published `seed=0` (`no-RB -> RB`) | Measured `no-RB` (`s0 / s1 / s2`) | Measured `RB` (`s0 / s1 / s2`) | Paired Ratio `no-RB / RB` (`min–max`, geom mean) | Residual MSE Geom Mean (`no-RB -> RB`) | Arm Status |
|---|---|---|---|---:|---:|---|
| **Laplace LSGAN** (`lap1`) | `5.86e-10 -> 3.49e-12` | `5.86e-10 / 4.57e-8 / 7.02e-8` | `4.70e-12 / 4.11e-12 / 4.17e-12` | `124.5x–16,839x` (`2,859x`) | `2.50e-4 -> 8.42e-7` | `pass_within_confounded_budget` (`3/3`) |
| **Laplace GAN** (`lap1`) | `8.12e-6 -> 2.39e-11` | `8.12e-6 / 8.42e-5 / 5.44e-4` | `1.48e-11 / 2.32e-11 / 2.94e-12` | `5.47e5x–1.85e8x` (`7.16e6x`) | `1.33e-1 -> 9.90e-7` | `pass_within_confounded_budget` (`3/3`) |
| **Klein-Gordon LSGAN** (`kle`) | `3.91e-3 -> 5.45e-5` | `3.91e-3 / 2.40e-2 / 1.56e-3` | `1.73e-4 / 2.40e-3 / 3.92e-3` | **`0.40x–22.59x`** (`4.48x`) | `7.72e-2 -> 1.43e-2` | **`fail_multi_seed_stability`** (`2/3`) |
| **Klein-Gordon GAN** (`kle`) | `1.65e-2 -> 4.75e-10` | `1.65e-2 / 1.49e-2 / 1.50e-2` | `2.15e-10 / 1.68e-9 / 2.42e-9` | `6.21e6x–7.68e7x` (`1.62e7x`) | `2.08e-1 -> 1.25e-6` | `pass_within_confounded_budget` (`3/3`) |

![Table 2 Exact-Solution and Residual MSE Comparison](figures/pinn_gan_table2_mse_comparison.png)

---

## 4. Four-Dimension Reviewer Audit & Failure Mechanism

1. **Assumption Audit (`if best_G_step > 1:` Silent Bug):** Upstream generator energy rollback only triggers when step 2 or later beats initial energy. Telemetry across the 12 RB runs shows `best_G_step in {0, 1}` in `8.0%–14.7%` of epochs (`lap1/LSGAN`), `10.5%–12.2%` (`lap1/GAN`), `21.4%–28.4%` (`kle/GAN`), and **`54.7%–59.7%` (`kle/LSGAN`)**. Without restoration on those epochs, `optiG` keeps the unrolled 20th inner iterate—driving `kle/LSGAN` seed-2 PDE residual MSE to `1.781` and overlapping baseline spreads.
2. **Baseline Fairness Audit (`20x` Confounder):** Upstream `--disable-rollback` both turns off rollback checks and shrinks `(G_iters, D_iters)` from `(20, 20)` to `(1, 1)` (`641–1,108 s` vs `7,739–12,986 s` per fit). The primary sweep alone cannot attribute the gains to rollback. See the matched-budget results below.
3. **Metric & Dense-Grid Audit:** Separate exact-solution (`val_solution_mse`) and PDE-residual (`val_residual_mse`) scoring plus `65x65` dense-interior evaluations match closely across all 24 fits (`kle/LSGAN RB seed=2` dense MSE `4.044e-3` vs `3.917e-3`), confirming failures reflect genuine solution degradation rather than collocation-grid artifacts.
4. **Compute & Scope Boundary:** `pos`, `burv`, and `rea` remain `NOT RUN`. The primary 24-fit sweep and secondary 18-fit causal ablations together isolate the step-budget and rollback-gate effects observed on `lap1` and `kle`.

![Training Curves and Generator Rollback Off-by-One Audit](figures/pinn_gan_rollback_diagnostics.png)

---

## 5. Causal Ablation Audit: 20x Step Budget & Off-by-One Rollback Dependency

Across `42` total NVIDIA T4 fits ([summary CSV](figures/pinn_gan_causal_ablation_summary.csv), [per-fit CSV](figures/pinn_gan_causal_ablation_per_fit.csv)), we evaluated two controlled regimes (`12` `matched_20_20_norb` fits on `ap-FyY1KaRlPt5EhhUvQKdxEb`, `$22.99769304`; `3` `kle/lsgan/rb strict` fits on `ap-7D8JmmWF4cMZ60itqmVBxB`, `$5.29974584`; `3` `lap1/gan/rb strict` fits on `ap-wLYCViyyxmWeP8kkpEjlQE`, `$5.95772116`):

| Arm | `No-RB (1/1)` Geom Mean | `No-RB (20/20 Matched)` Geom Mean | `RB (Upstream >1)` Geom Mean | `RB (Strict >=0)` Geom Mean | Causal Finding |
|---|---:|---:|---:|---:|---|
| **`lap1 / LSGAN`** | `1.234e-8` | **`5.122e-13`** | `4.318e-12` | — | Matched `20/20` beats `RB` by `8.43x` across 3/3 seeds (`0.43–0.56e-12`). |
| **`lap1 / GAN`** | `7.190e-5` | `2.424e-11` | **`1.005e-11`** | `8.326e-7` | `20/20` captures `2.97e6x` (`RB` adds `2.41x`); `strict` freezes `92.0%` at `G=0`. |
| **`kle / LSGAN`** | `5.276e-3` | **`3.775e-4`** | `1.177e-3` | `1.817e-2` | `20/20` beats `RB` by `3.12x` and cures `s2` divergence; `strict` freezes `98.8%`. |
| **`kle / GAN`** | `1.548e-2` | `1.215e-6` | **`9.570e-10`** | — | Only arm with a large matched-budget rollback gain (`1,270x`; rescues `s1` `1.65e-2 -> 1.68e-9`); `lap1/GAN` adds `2.41x`. |

Why does fixing an obvious off-by-one bug (`best_G_step > 1 -> >= 0`) degrade training? Under `strict` monotonic rollback, whenever all 20 inner steps increase sampled residual energy relative to step 0, weights reset without resetting Adam moments or noise barriers, trapping `G` at `best_G_step = 0` for **`96.85%–99.93%` (`kle/LSGAN`)** and **`78.73%–99.00%` (`lap1/GAN`)** of epochs. The upstream `best_G_step > 1` bug acts as an accidental escape hatch whenever `best_G_step in {0, 1}`.

![Causal Decomposition Across Four Regimes and Trajectory Curves](figures/pinn_gan_causal_ablation.png)
