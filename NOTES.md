# SciML Reading Card & Formula <-> Code Audit (`arXiv:2605.15959v2`)

**Paper:** *When and Why Adversarial Training Improves PINNs: A Neural Tangent Kernel Perspective* (Cao, So, Wang, Wang — [arXiv:2605.15959v2](https://arxiv.org/abs/2605.15959v2))  
**Upstream Code:** [`realcrane/PINN-GAN`](https://github.com/realcrane/PINN-GAN) @ `081527f087b8228c4d2ebc8d17f5775f5f9911c6`  
**Audit Target:** **Table 2, Page 9** (`GAN` / `LSGAN` +/- NTK & Residual-Energy Rollback)  
**Status:** Reduced-scale 3-seed primary sweep (`24` T4 fits) plus secondary causal ablation (`18` T4 fits, `42` total) complete on `lap1` and `kle` (verdict **`inconclusive`**); `pos`, `burv`, and `rea` remain **`NOT RUN`**.

---

## 1. Pass 1-2 Reading Card

### Core Claim & Hypothesis
Adversarial PINNs (GAN, LSGAN, WGAN-GP) induce collocation-point residual multipliers $\gamma(r)$ through the discriminator:
- **NTK Energy Descent Criterion:** Along the adversarial generator flow $\dot{\theta}$, first-order residual energy $E(r) = \frac{1}{2}\|r\|_2^2$ evolves as $\dot{E} = r^\top K_{rr}^G \gamma$, so energy descent requires $s = r^\top K_{rr}^G \gamma < 0$ (whereas positive values $s > 0$ indicate ascent/instability violations, summarized in Table 1). Accordingly, `denn/algos_NTK.py` searches for discriminator weights minimizing $s$ (`score_after_D < best_D_score - tol_D`).
- **Paper Table 2 Claim:** With fixed architecture (`MLP` + residual skip blocks, `Tanh`) and default Adam (`lr=1e-3`, `betas=(0.9, 0.999)`), enabling NTK-guided discriminator rollback + residual-energy generator rollback cuts validation MSE by 2–7 orders of magnitude across Poisson (`pos`), Laplace (`lap1`), Viscous Burgers (`burv`), Reaction-Diffusion (`rea`), and Klein-Gordon (`kle`).

### Falsification Criteria & Multi-Seed Audit Design
1. Authors ran a **single seed** (`modelseed=0`, `seed=0`) per entry (`experiments_plot/runs/*`).
2. An arm fails multi-seed stability if across fresh seeds `{0, 1, 2}`, RB fails to deliver a clear (`>= 10x`) validation MSE gain over `no-RB`, or if RB seed spread overlaps the `no-RB` baseline spread.
3. Because GAN/LSGAN training optimizes PDE residuals $r$ rather than exact solutions $u^*$, our audit scores **exact-solution validation MSE** separately from **validation PDE residual MSE/energy**, plus an independent `65x65` analytical dense-interior evaluation via [`claims/pinn_gan_table2/src/pde_reference.py`](claims/pinn_gan_table2/src/pde_reference.py).

---

## 2. Pass 3 Formula <-> Code Audit Table

| Concept / Symbol | Paper Specification (`arXiv:2605.15959v2`) | Pinned Code Location (`realcrane/PINN-GAN @ 081527f0`) | Audit Finding / Divergence |
|---|---|---|---|
| **Adversarial residual weights $\gamma$** | GAN: $\frac{1}{N} \frac{D'(r)}{1 - D(r) + \varepsilon}$; LSGAN: $-\frac{1}{N} D'(r)(D(r) - 1)$ | `denn/algos_NTK.py` (`compute_gamma`, lines 31–61) | Exact match in code (`eps = 1e-14`), evaluated via autograd on detached $r$. Verified by finite difference in offline tests. |
| **Matrix-free NTK directional score $r^\top K_{rr}^G \gamma$** | Avoid $N \times N$ $K_{rr}$ materialization by inner-producting backprop gradients | `denn/algos_NTK.py` (`compute_rKr_gamma`, lines 64–101) | Exact identity $\langle J_r^\top r, J_r^\top \gamma \rangle = r^\top (J_r J_r^\top) \gamma$. Verified against explicit Jacobian to `< 1e-11` in `float64`. |
| **Generator rollback rule** | Accept generator step only if PDE residual energy $E(r)$ decreases; otherwise roll back | `denn/algos_NTK.py` (`train_GAN_2D`, lines 319–321) | **BUG / ASYMMETRY:** Restoration executes only `if best_G_step > 1: G.load_state_dict(best_G_state)`. Whenever `best_G_step == 0` (all steps degraded $E$) or `best_G_step == 1` (steps 2..20 degraded $E$), `G` silently keeps step `G_iters` instead of rolling back. |
| **Discriminator rollback loop** | Roll back `D` step if $r^\top K_{rr}^G \gamma$ fails to improve | `denn/algos_NTK.py` (`train_GAN_2D`, lines 268–274) | Restoration `D.load_state_dict(best_D_state)` runs **inside** `for i in range(actual_D_iters):` on every step `i`, but `optiD` Adam first/second moments (`exp_avg`, `exp_avg_sq`) are **not** rolled back. |
| **RB vs no-RB control** | Same optimizer/budget except rollback acceptance rule | `run_experiment.py` (`disable_rollback`, lines 102–116) | **CONFOUNDER:** `--disable-rollback` changes both `(ntk, energy)` from `True -> False` AND `(G_iters, D_iters)` from `(20, 20) -> (1, 1)`. |
| **Burgers training MSE** | Exact solution MSE on training collocation set | `denn/pde_problems.py` (`BurgersViscous.get_solution`, lines 439–447) + `denn/algos_NTK.py` (line 349) | **GRID MISMATCH:** `sampling: perturb` jitters `(xs_eval, ys_eval)`, but `BurgersViscous.get_solution(x, t)` ignores `(x, t)` and returns the FFT solution on the **unjittered** base grid. `val_mse` uses unjittered coordinates so `val_mse` remains exact, explaining Table 2 Burgers `val < train`. |
| **Laplace 1 vs Laplace 2 & Table 5 grids** | 5 PDE benchmarks in Table 2 + Table 5 HPs | `denn/config/{lap1,lap2,burv,rea,pos}_ntk_*.yaml` & `experiments_plot/runs/` | Verified against bundled `.npy` curves: Table 2 "Laplace" = **`lap1`** (`3.49e-12` LSGAN-RB, `2.39e-11` GAN-RB); `lap2` uses the boundary conditions in Appendix H.3.1 and is the Laplace case in H.3.3. `burv` YAML runs `65x65` vs Table 5's `32x32`; `rea` YAML `step_size=25` vs Table 5 `10`; `pos` YAML `step_size=10` vs Table 5 `9`. |
| **GAN vs LSGAN discriminator** | Same architecture comparison caveat | `denn/config/*_ntk_gan.yaml` vs `*_ntk_lsgan.yaml` | `gan` configs set `spectral_norm: true, residual: true, regress: false`; `lsgan` configs set `spectral_norm: false, residual: false, regress: true`. |

---

## 3. Stage 1 Pilot & Hardware Calibration (`pinn-gan-pilot-v1`, `pinn-gan-bench-v1`)

1. **L4 Timing Pilot (`pinn-gan-pilot-v1`, Modal App `ap-62naGmYg0QwKXjTkYjbvvx`, `$0.32939275`):**
   - Verified `audit_upstream_curves` (`20/20` curves match Table 2 within tolerance, 0 mismatches) and 4 short (`niters=100`, `seed=0`) `GAN` fits (`lap1` & `kle` × `{rb, norb}`).
   - Extrapolated full-epoch RB runtime to `3.6–5.2 h` per fit on L4 (`> FIT_TIMEOUT_S = 5,400 s`), establishing that epoch-level atomic checkpointing was required before launching any full sweep.
2. **Epoch-Level Resume Parity & Hardware Benchmark (`pinn-gan-bench-v1`, Modal App `ap-GsI7rCKOc8CEdUBFFMDAas`, `$0.21815384`):**
   - Built vendor-free [`claims/pinn_gan_table2/src/checkpoint_runner.py`](claims/pinn_gan_table2/src/checkpoint_runner.py) persisting model/optimizer/scheduler states, sampling buffers, loss/MSE arrays, and NumPy/PyTorch/CUDA RNG states atomically to `last.ckpt`.
   - `--mode verify_resume_parity` (4 epochs continuous upstream trainer vs `2+2` chunked checkpoint runner on CPU) passed with **`0.0`** max parameter delta, **`0.0`** validation MSE delta, and exact `best_G_step` equality.
   - Cloud L4 `50+50` epochs reproduced continuous `P4-1` 100-epoch `lap1/gan/rb` identically (`final_val_mse = 8.658518e-5`, delta `0.0`).
   - Hardware speed benchmark (`100` epochs `lap1/gan/rb`): **NVIDIA T4** took `293.6868 s` (`146.81 + 146.88 s`) vs **NVIDIA L4** `400.3082 s` (`1.363x` faster and `42.6%` cheaper per fit at list rates; CPU `20` epochs took `161.2401 s`, `~806.2 s/100 ep`).

---

## 4. Stage 2 Reduced-Scale Sweep (`pinn-gan-sweep-t4-v1`, 24 NVIDIA T4 Fits)

Executed detached via [`modal_app.py`](modal_app.py) (`ap-HQrRSNW8RpmCxtHhS8L3tX`, orchestrator Call `fc-01M8V16DHSS6GNN4C9C07TXWHZ`, `4` chunked rounds, `max_chunk_seconds=3300`, `checkpoint_every=250`, all `24/24` fits complete and finite):
- **Timed Training & Billing Reconciliation:** Sum of worker `elapsed_s` across 24 fits is **`126,651.687896 s` (`35.181024 GPU-hours`)**. Recorded Modal billing for `ap-HQrRSNW8RpmCxtHhS8L3tX` totaled **`$25.46292532`** (`T4`: `$19.55813915`, `CPU`: `$3.55992407`, `Memory`: `$2.34030390`, `Network Egress`: `$0.00455820`); Modal billing includes orchestrator and chunk container startup/teardown overhead alongside timed fit loops.

### 4.1 Multi-Seed Validation Solution MSE & Paired Speedup (`seeds 0, 1, 2`)

| Arm (`PDE / Method / RB`) | Paper Table 2 (`seed=0`) | Measured `seed=0` | `seed=1` | `seed=2` | Geom Mean (`val_solution_mse`) | Paired `no-RB / RB` Ratios (`s0 / s1 / s2`) | Spread Non-Overlapping? |
|---|---:|---:|---:|---:|---:|---|---|
| `lap1 / lsgan / norb` (`3,000` ep) | `5.86e-10` | `5.856e-10` | `4.573e-8` | `7.021e-8` | `1.234e-8` | — | — |
| `lap1 / lsgan / rb` (`3,000` ep) | `3.49e-12` | `4.703e-12` | `4.105e-12` | `4.170e-12` | `4.318e-12` | `124.51x / 11,140.24x / 16,839.00x` | Yes (`3/3`) |
| `lap1 / gan / norb` (`3,000` ep) | `8.12e-6` | `8.118e-6` | `8.418e-5` | `5.439e-4` | `7.190e-5` | — | — |
| `lap1 / gan / rb` (`3,000` ep) | `2.39e-11` | `1.485e-11` | `2.321e-11` | `2.942e-12` | `1.005e-11` | `5.468e5x / 3.626e6x / 1.849e8x` | Yes (`3/3`) |
| `kle / lsgan / norb` (`4,000` ep) | `3.91e-3` | `3.909e-3` | `2.402e-2` | `1.564e-3` | `5.276e-3` | — | — |
| `kle / lsgan / rb` (`4,000` ep) | `5.45e-5` | `1.730e-4` | `2.405e-3` | **`3.917e-3`** | `1.177e-3` | `22.59x / 9.99x / 0.399x` (**`2.50x` worse**) | **No** (`2/3` win, seed 2 fails) |
| `kle / gan / norb` (`4,000` ep) | `1.65e-2` | `1.652e-2` | `1.491e-2` | `1.504e-2` | `1.548e-2` | — | — |
| `kle / gan / rb` (`4,000` ep) | `4.75e-10` | `2.152e-10` | `1.681e-9` | `2.423e-9` | `9.570e-10` | `7.677e7x / 8.870e6x / 6.209e6x` | Yes (`3/3`) |

### 4.2 Independent Residual, Dense-Grid & Rollback-Trace Diagnostics

1. **Exact Seed-0 Baseline Parity:** All four `no-RB` `seed=0` validation MSEs match Table 2 (`5.856e-10` vs `5.86e-10`, `8.118e-6` vs `8.12e-6`, `3.909e-3` vs `3.91e-3`, `1.652e-2` vs `1.65e-2`), confirming identical initialization and PDE scaling before adversarial drift.
2. **Why `kle / lsgan / rb` Fails Multi-Seed Stability:**
   - Across `seeds 0, 1, 2`, `kle/lsgan/rb` triggers `best_G_step in {0, 1}` in **`58.28%` (`2,183+148`), `59.65%` (`2,253+133`), and `54.70%` (`2,035+153`)** of all `4,000` epochs—meaning more than half of all epochs silently fail to roll back the generator!
   - Simultaneously, NTK energy-ascent violations (`r^T K_rr gamma > 0`) occur in `51.88%–61.03%` of epochs (`kle/lsgan/rb`). On `seed=2`, final validation PDE residual MSE blows up to **`1.781280`** (`71.0x` worse than `kle/lsgan/norb` seed-2 `0.025078`), and `65x65` dense interior solution MSE reaches `4.044102e-3` (`val_solution_mse = 3.917407e-3`).
   - By contrast, silent G-rollback failures remain much lower on `lap1/lsgan/rb` (`8.0%–14.7%`), `lap1/gan/rb` (`10.5%–12.2%`), and `kle/gan/rb` (`21.4%–28.4%`), where `r^T K_rr gamma > 0` averages `18.5%–37.5%`.
3. **Dense-Interior & System Metrics:** Across all 24 fits, `65x65` dense-interior solution MSE closely tracks the `33x33` validation grid MSE, ruling out grid-collocation overfitting. Host RSS peaked at `3.505–3.549 GiB` and peak CUDA allocation stayed at `196.1–247.5 MiB`.
4. **Verdict & Open Scope (`inconclusive`):** Because (i) `kle/LSGAN` fails multi-seed stability and overlaps `no-RB`, (ii) `RB` executes up to `20x` more inner steps than upstream `no-RB`, and (iii) only `2/5` PDEs (`lap1`, `kle`) are tested (`pos`, `burv`, `rea` unrun), the primary Table 2 sweep verdict is **`inconclusive`**.

---

## 5. Secondary Causal Ablation Study (18 T4 Fits; 42 Fits Combined)

[Appendix H.3.3](https://arxiv.org/html/2605.15959v2#A8.SS3.SSS3) (pp. 68–70, Figs. 10–11) reports matched 20:20 comparisons. The bundled final validation MSE is 2.07e-8 without rollback and 4.75e-10 with rollback for kle/GAN, consistent with our matched-budget finding. For lap2/LSGAN it is 3.96e-5 without rollback and 1.93e-12 with rollback. The Laplace case uses the boundary conditions in Appendix H.3.1, a distinct configuration from our lap1 sweep. H.3.3 omits lap1 and kle/LSGAN.

To isolate both Pass 3 audit mechanisms in our sweep, we executed 18 additional NVIDIA T4 fits across three detached Modal apps (`169,652.723064 s` = `47.125756 GPU-hours`, total C1 billing **`$34.25516004`**; cumulative Modal billing across Pilot, Benchmark, Primary Sweep, and C1 Ablations = **`$60.26563195`**):
1. **Matched 20/20 Inner-Step Control (`pinn-gan-ablation-20x20-t4-v1`):** App `ap-FyY1KaRlPt5EhhUvQKdxEb` (Call `fc-01M8VTKWMTW963SNPAN0TSNDY6`, `4` rounds, `12` fits: `lap1,kle × gan,lsgan × norb × seeds 0..2`, **`$22.99769304`** = `T4 $17.64388545 + CPU $3.23419031 + Memory $2.11535429 + Egress $0.00426299`). Uses `(G_iters=20, D_iters=20, ntk=False, energy=False)`.
2. **Strict Generator Rollback (`kle/LSGAN`):** App `ap-7D8JmmWF4cMZ60itqmVBxB` (`pinn-gan-ablation-strict-kle-lsgan-t4-v1`, Call `fc-01M8VTN2WWY3MRMF0VRCV698XN`, `3` rounds, `3` fits, **`$5.29974584`** = `T4 $4.02262655 + CPU $0.78558758 + Memory $0.49043573 + Egress $0.00109598`). Enforces `g_rollback_rule=strict` (`best_G_step >= 0`).
3. **Strict Generator Rollback (`lap1/GAN`):** App `ap-wLYCViyyxmWeP8kkpEjlQE` (`pinn-gan-ablation-strict-lap1-gan-t4-v1`, Call `fc-01M8VTNJPTPN6EQK47X1ECEJ85`, `4` rounds, `3` fits, **`$5.95772116`** = `T4 $4.48542274 + CPU $0.91705107 + Memory $0.55380802 + Egress $0.00143933`). Enforces `g_rollback_rule=strict`.

| Arm (`PDE / Method`) | `no-RB (1/1)` Geom Mean | `no-RB (20/20)` (`s0 / s1 / s2`, Geom Mean) | `RB (upstream >1)` Geom Mean | `RB (strict >=0)` (`s0 / s1 / s2`, Geom Mean) | Key Causal Takeaway |
|---|---:|---|---:|---|---|
| **`lap1 / LSGAN`** | `1.234e-8` | `5.65e-13 / 5.54e-13 / 4.30e-13` (**`5.122e-13`**) | `4.318e-12` | — | **`no-RB (20/20)` beats `RB` by `8.43x` (3/3 seeds)**; gain comes from 20x steps. |
| **`lap1 / GAN`** | `7.190e-5` | `2.87e-11 / 2.42e-11 / 2.05e-11` (`2.424e-11`) | `1.005e-11` | `4.38e-11 / 5.84e-5 / 2.26e-4` (**`8.326e-7`**) | 20x steps deliver **`2.97e6x`** (`RB` adds `2.41x`); `strict` freezes at `G=0` (`92.0%` mean) & collapses `s1,s2`. |
| **`kle / LSGAN`** | `5.276e-3` | `5.10e-4 / 2.60e-4 / 4.06e-4` (**`3.775e-4`**) | `1.177e-3` | `9.20e-3 / 2.54e-2 / 2.57e-2` (**`1.817e-2`**) | **`no-RB (20/20)` beats `RB` by `3.12x`** & cures `s2` `1.78` spike (`1.00e-3`); `strict` freezes `98.8%` at `G=0`. |
| **`kle / GAN`** | `1.548e-2` | `1.71e-8 / 1.65e-2 / 6.38e-9` (`1.215e-6`) | **`9.570e-10`** | — | **Only arm helped by rollback:** rescues `s1` collapse (`9.79e6x`) and cuts `s0/s2` by `79.5x / 2.63x`. |

- **Mechanistic Interpretation:** Because upstream PINN-GAN rolls back network weights without resetting Adam first/second moments (or when stochastic grid jitter creates uphill steps from `step 0`), strict monotonic restoration (`best_G_step >= 0`) rejects all 20 candidate steps in `78.73%–99.93%` of epochs (`lap1/GAN strict`: `2,362 / 2,946 / 2,970` of `3,000`; `kle/LSGAN strict`: `3,874 / 3,997 / 3,989` of `4,000`). Upstream's `if best_G_step > 1:` bug unintentionally supplies non-monotone escape perturbations, explaining why fixing the bug alone collapses training. Outputs are indexed in [`figures/pinn_gan_causal_ablation_summary.csv`](figures/pinn_gan_causal_ablation_summary.csv), [`figures/pinn_gan_causal_ablation_per_fit.csv`](figures/pinn_gan_causal_ablation_per_fit.csv), [`figures/pinn_gan_causal_ablation_trajectories.csv`](figures/pinn_gan_causal_ablation_trajectories.csv), and [`figures/pinn_gan_causal_ablation.png`](figures/pinn_gan_causal_ablation.png).
