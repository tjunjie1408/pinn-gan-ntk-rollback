# SciML Reading Card & Formula <-> Code Audit (`arXiv:2605.15959v2`)

**Paper:** *When and Why Adversarial Training Improves PINNs: A Neural Tangent Kernel Perspective* (Cao, So, Wang, Wang — [arXiv:2605.15959v2](https://arxiv.org/abs/2605.15959v2))  
**Upstream Code:** [`realcrane/PINN-GAN`](https://github.com/realcrane/PINN-GAN) @ `081527f087b8228c4d2ebc8d17f5775f5f9911c6`  
**Audit Target:** **Table 2, Page 9** (`GAN` / `LSGAN` +/- NTK & Residual-Energy Rollback)  
**Status:** Pass 1-3 reading & static source audit complete; GPU pilot and multi-seed sweep **NOT RUN**.

---

## 1. Pass 1-2 Reading Card

### Core Claim & Hypothesis
Adversarial PINNs (GAN, LSGAN, WGAN-GP) induce collocation-point residual multipliers $\gamma(r)$ through the discriminator:
- **NTK Energy Descent Criterion:** Along the adversarial generator flow $\dot{\theta}$, first-order residual energy $E(r) = \frac{1}{2}\|r\|_2^2$ evolves as $\dot{E} = r^\top K_{rr}^G \gamma$, so energy descent requires $s = r^\top K_{rr}^G \gamma < 0$ (whereas positive values $s > 0$ indicate ascent/instability violations, summarized in Table 1). Accordingly, `denn/algos_NTK.py` searches for discriminator weights minimizing $s$ (`score_after_D < best_D_score - tol_D`).
- **Paper Table 2 Claim:** With fixed architecture (`MLP` + residual skip blocks, `Tanh`) and default Adam (`lr=1e-3`, `betas=(0.9, 0.999)`), enabling NTK-guided discriminator rollback + residual-energy generator rollback cuts validation MSE by 2-7 orders of magnitude across Poisson (`pos`), Laplace (`lap1`), Viscous Burgers (`burv`), Reaction-Diffusion (`rea`), and Klein-Gordon (`kle`).

### Falsification Criteria & Multi-Seed Audit Design
1. Authors ran a **single seed** (`modelseed=0`, `seed=0`) per entry (`experiments_plot/runs/*`).
2. Falsified if across multiple fresh seeds, RB fails to achieve clear (~1+ order-of-magnitude) validation MSE gains over non-RB on Laplace or Klein-Gordon, or if baseline seed spread overlaps RB.
3. Because GAN/LSGAN training optimizes PDE residuals $r$ rather than exact solutions $u^*$, our audit scores **exact-solution validation MSE** separately from **validation PDE residual MSE/energy**, plus an independent analytical dense-grid evaluation via `claims/pinn_gan_table2/src/pde_reference.py`.

---

## 2. Pass 3 Formula <-> Code Audit Table

| Concept / Symbol | Paper Specification (`arXiv:2605.15959v2`) | Pinned Code Location (`realcrane/PINN-GAN @ 081527f0`) | Audit Finding / Divergence |
|---|---|---|---|
| **Adversarial residual weights $\gamma$** | GAN: $\frac{1}{N} \frac{D'(r)}{1 - D(r) + \varepsilon}$; LSGAN: $-\frac{1}{N} D'(r)(D(r) - 1)$ | `denn/algos_NTK.py` (`compute_gamma`, lines 31-61) | Exact match in code (`eps = 1e-14`), evaluated via autograd on detached $r$. Verified by finite difference in offline tests. |
| **Matrix-free NTK directional score $r^\top K_{rr}^G \gamma$** | Avoid $N \times N$ $K_{rr}$ materialization by inner-producting backprop gradients | `denn/algos_NTK.py` (`compute_rKr_gamma`, lines 64-101) | Exact identity $\langle J_r^\top r, J_r^\top \gamma \rangle = r^\top (J_r J_r^\top) \gamma$. Verified against explicit Jacobian to `< 1e-11` in `float64`. |
| **Generator rollback rule** | Accept generator step only if PDE residual energy $E(r)$ decreases; otherwise roll back | `denn/algos_NTK.py` (`train_GAN_2D`, lines 319-321) | **BUG / ASYMMETRY:** Restoration executes only `if best_G_step > 1: G.load_state_dict(best_G_state)`. Whenever `best_G_step == 0` (all steps degraded $E$) or `best_G_step == 1` (steps 2..20 degraded $E$), `G` silently keeps step `G_iters` instead of rolling back! |
| **Discriminator rollback loop** | Roll back `D` step if $r^\top K_{rr}^G \gamma$ fails to improve | `denn/algos_NTK.py` (`train_GAN_2D`, lines 268-274) | Restoration `D.load_state_dict(best_D_state)` runs **inside** `for i in range(actual_D_iters):` on every step `i`, but `optiD` Adam first/second moments (`exp_avg`, `exp_avg_sq`) are **not** rolled back. |
| **RB vs no-RB control** | Same optimizer/budget except rollback acceptance rule | `run_experiment.py` (`disable_rollback`, lines 102-116) | **CONFOUNDER:** `--disable-rollback` changes both `(ntk, energy)` from `True -> False` AND `(G_iters, D_iters)` from `(20, 20) -> (1, 1)`. A clean causal ablation (`ablation_mode=matched_20_20_norb`) isolates rollback at fixed `20/20` inner steps. |
| **Burgers training MSE** | Exact solution MSE on training collocation set | `denn/pde_problems.py` (`BurgersViscous.get_solution`, lines 439-447) + `denn/algos_NTK.py` (line 349) | **GRID MISMATCH:** `sampling: perturb` jitters `(xs_eval, ys_eval)`, but `BurgersViscous.get_solution(x, t)` ignores `(x, t)` and returns the FFT solution on the **unjittered** base grid. `val_mse` uses unjittered coordinates so `val_mse` remains exact, explaining Table 2 Burgers `val < train`! |
| **Laplace 1 vs Laplace 2 & Table 5 grids** | 5 PDE benchmarks in Table 2 + Table 5 HPs | `denn/config/{lap1,lap2,burv,rea,pos}_ntk_*.yaml` & `experiments_plot/runs/` | Verified against bundled `.npy` curves: Table 2 "Laplace" = **`lap1`** (`3.49e-12` LSGAN-RB, `2.39e-11` GAN-RB); `lap2` is Appendix H.3.3. `burv` YAML runs `65x65` vs Table 5's `32x32`; `rea` YAML `step_size=25` vs Table 5 `10`; `pos` YAML `step_size=10` vs Table 5 `9`. |
| **GAN vs LSGAN discriminator** | Same architecture comparison caveat | `denn/config/*_ntk_gan.yaml` vs `*_ntk_lsgan.yaml` | `gan` configs set `spectral_norm: true, residual: true, regress: false`; `lsgan` configs set `spectral_norm: false, residual: false, regress: true`. |

---

## 3. Compute Budget & Experimental Execution Plan

Upstream Table 6 reports **3.27-4.98 h** per full RB run on an RTX 4070 Laptop GPU (`20` inner steps x `3,000-4,500` outer epochs with higher-order autograd + NTK dot products). Therefore, before running any multi-seed sweep:
1. **Stage 0 (Complete, Offline CPU):** Analytical PDE checks (`pos`, `lap1`, `rea`, `kle`), matrix-free NTK vs explicit Jacobian parity, and rollback witness tests.
2. **Stage 1 (Modal L4 Timing Pilot — `NOT RUN`):** Run 4 short (`niters=100`) L4 fits (`lap1`, `kle` x `gan` x `{rb, norb}`) plus `audit_upstream_curves` (`20/20` parity vs Table 2) to measure wall-clock `s/100 epochs`, VRAM, and host RSS.
3. **Stage 2 (Paired Multi-Seed Sweep — `NOT RUN`):** Execute 3 paired seeds (`0, 1, 2`) on priority equations (`lap1`, `kle`, optionally all 5 PDEs) with Volume JSON/checkpoint persistence and controlled `matched_20_20_norb` ablation where budget permits.
