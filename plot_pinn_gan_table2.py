"""Render Table 2 MSE comparison and rollback-diagnostic figures offline."""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

FIGURES = Path(__file__).resolve().parent / "figures"

ARM_ORDER = [
    ("lap1", "lsgan", "Laplace\nLSGAN"),
    ("lap1", "gan", "Laplace\nGAN"),
    ("kle", "lsgan", "Klein-Gordon\nLSGAN"),
    ("kle", "gan", "Klein-Gordon\nGAN"),
]

SHORT_ARM = {
    ("lap1", "lsgan"): "lap1 LSGAN",
    ("lap1", "gan"): "lap1 GAN",
    ("kle", "lsgan"): "kle LSGAN",
    ("kle", "gan"): "kle GAN",
}


def read_csv(
    path: Path, integers: tuple[str, ...] = (), floats: tuple[str, ...] = ()
) -> list[dict[str, object]]:
    with path.open(newline="", encoding="utf-8") as stream:
        rows: list[dict[str, object]] = list(csv.DictReader(stream))
    for row in rows:
        for field in integers:
            row[field] = int(str(row[field]))
        for field in floats:
            val = str(row[field])
            row[field] = float(val) if val else None
    return rows


def plot_mse_comparison(
    per_fit: list[dict[str, object]],
    summary: list[dict[str, object]],
    figures_dir: Path,
) -> Path:
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 9,
            "axes.spines.top": False,
            "axes.spines.right": False,
        }
    )
    fig, axes = plt.subplots(1, 2, figsize=(12.2, 5.2))
    fig.subplots_adjust(left=0.08, right=0.98, top=0.80, bottom=0.18, wspace=0.23)

    summary_map = {
        (str(r["problem"]), str(r["method"]), str(r["rollback"])): r for r in summary
    }
    seed_offsets = {0: -0.045, 1: 0.0, 2: 0.045}

    panels = [
        ("val_solution_mse", "res_or_sol", "Validation Solution MSE", "(a) Exact-Solution Validation MSE"),
        ("val_residual_mse", "res_only", "Validation PDE Residual MSE", "(b) Independent Validation PDE Residual MSE"),
    ]

    for panel_idx, (metric_key, _kind, ylabel, title) in enumerate(panels):
        ax = axes[panel_idx]
        for idx, (prob, meth, _label) in enumerate(ARM_ORDER):
            for rb, x_shift, color, marker, rb_label in (
                ("norb", -0.17, "#d95f02", "o", "No-RB (1/1 inner steps)"),
                ("rb", 0.17, "#1b9e77", "s", "NTK + Energy RB (20/20)"),
            ):
                pts = sorted(
                    (
                        r
                        for r in per_fit
                        if r["problem"] == prob and r["method"] == meth and r["rollback"] == rb
                    ),
                    key=lambda r: int(r["seed"]),  # type: ignore[arg-type]
                )
                xs = [idx + x_shift + seed_offsets.get(int(r["seed"]), 0.0) for r in pts]  # type: ignore[arg-type]
                ys = [float(r[metric_key]) for r in pts]  # type: ignore[arg-type]
                ax.scatter(
                    xs,
                    ys,
                    color=color,
                    marker=marker,
                    s=46,
                    alpha=0.88,
                    edgecolors="white",
                    linewidths=0.6,
                    label=rb_label if panel_idx == 0 and idx == 0 else None,
                    zorder=4,
                )
                s_row = summary_map[(prob, meth, rb)]
                gm_key = "val_mse_geom_mean" if metric_key == "val_solution_mse" else "res_mse_geom_mean"
                gm = float(s_row[gm_key])  # type: ignore[arg-type]
                ax.hlines(
                    gm,
                    idx + x_shift - 0.085,
                    idx + x_shift + 0.085,
                    colors=color,
                    linewidths=2.2,
                    zorder=5,
                )
                if panel_idx == 0:
                    pub = float(s_row["published_val_mse"])  # type: ignore[arg-type]
                    ax.scatter(
                        [idx + x_shift],
                        [pub],
                        facecolors="none",
                        edgecolors="#1f2937",
                        marker="D",
                        s=62,
                        linewidths=1.3,
                        label="Paper Table 2 (seed=0)" if idx == 0 and rb == "rb" else None,
                        zorder=6,
                    )

        ax.set_yscale("log")
        ax.set_xticks(range(len(ARM_ORDER)), [lbl for _, _, lbl in ARM_ORDER])
        ax.set_xlim(-0.55, len(ARM_ORDER) - 0.45)
        ax.set_ylabel(ylabel)
        ax.set_title(title, loc="left", fontweight="bold")
        ax.grid(alpha=0.25, which="both", lw=0.6)

    axes[0].set_ylim(1e-12, 1e-1)
    axes[1].set_ylim(2e-7, 12.0)
    axes[0].annotate(
        "kle LSGAN seed 2:\nRB 2.50x worse than no-RB",
        xy=(2.17 + seed_offsets[2], 3.917407e-3),
        xytext=(1.38, 1.8e-6),
        fontsize=8,
        color="#9b1c1c",
        arrowprops={"arrowstyle": "->", "color": "#9b1c1c", "lw": 1.0, "connectionstyle": "arc3,rad=0.14"},
    )
    axes[1].annotate(
        "kle LSGAN seed 2:\nresidual = 1.78",
        xy=(2.17 + seed_offsets[2], 1.78128),
        xytext=(0.75, 2.3),
        fontsize=8,
        color="#9b1c1c",
        arrowprops={"arrowstyle": "->", "color": "#9b1c1c", "lw": 1.0},
    )

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        loc="lower center",
        ncol=3,
        bbox_to_anchor=(0.5, 0.02),
        frameon=False,
    )
    fig.text(
        0.08,
        0.93,
        "PINN-GAN + NTK Rollback Multi-Seed Audit (NVIDIA T4, Seeds 0, 1, 2)",
        fontsize=13.5,
        fontweight="bold",
    )
    fig.text(
        0.08,
        0.875,
        "Laplace (3,000 epochs) & Klein-Gordon (4,000 epochs) | Horizontal bars = geometric means | Confounder: RB runs 20/20 inner steps vs no-RB 1/1",
        fontsize=9.2,
        color="#4b5563",
    )

    out = figures_dir / "pinn_gan_table2_mse_comparison.png"
    fig.savefig(
        out,
        dpi=180,
        facecolor="white",
        metadata={"Software": "matplotlib"},
    )
    plt.close(fig)
    return out


def plot_rollback_diagnostics(
    per_fit: list[dict[str, object]],
    trajectories: list[dict[str, object]],
    figures_dir: Path,
) -> Path:
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 9,
            "axes.spines.top": False,
            "axes.spines.right": False,
        }
    )
    fig, axes = plt.subplots(1, 2, figsize=(12.6, 5.2))
    fig.subplots_adjust(left=0.07, right=0.98, top=0.80, bottom=0.22, wspace=0.25)

    ax_traj, ax_diag = axes
    curve_specs = [
        ("lap1", "gan", "norb", "#f97316", "--", "lap1 GAN no-RB (seeds 0-2)"),
        ("lap1", "gan", "rb", "#0f766e", "-", "lap1 GAN RB (seeds 0-2)"),
        ("kle", "lsgan", "norb", "#a16207", ":", "kle LSGAN no-RB (seeds 0-2)"),
        ("kle", "lsgan", "rb", "#be123c", "-", "kle LSGAN RB (seeds 0-2)"),
    ]
    for prob, meth, rb, color, linestyle, label in curve_specs:
        for seed in (0, 1, 2):
            pts = sorted(
                (
                    r
                    for r in trajectories
                    if r["problem"] == prob
                    and r["method"] == meth
                    and r["rollback"] == rb
                    and int(r["seed"]) == seed  # type: ignore[arg-type]
                ),
                key=lambda r: int(r["epoch"]),  # type: ignore[arg-type]
            )
            ax_traj.plot(
                [int(r["epoch"]) for r in pts],  # type: ignore[arg-type]
                [max(float(r["val_mse"]), 1e-13) for r in pts],  # type: ignore[arg-type]
                color=color,
                linestyle=linestyle,
                linewidth=1.7 if seed == 0 else 1.25,
                alpha=0.92 if seed == 0 else 0.72,
                label=label if seed == 0 else None,
            )

    ax_traj.set_yscale("log")
    ax_traj.set_ylim(1e-12, 1.0)
    ax_traj.set_xlim(0, 4050)
    ax_traj.set_xlabel("Training Epoch")
    ax_traj.set_ylabel("Validation Solution MSE")
    ax_traj.set_title("(a) Training MSE Curves: lap1 GAN vs kle LSGAN", loc="left", fontweight="bold")
    ax_traj.grid(alpha=0.25, which="both", lw=0.6)
    ax_traj.legend(loc="lower left", fontsize=7.8, frameon=True, facecolor="white", framealpha=0.88)

    rb_fits = []
    for prob, meth, _lbl in ARM_ORDER:
        sub = sorted(
            (r for r in per_fit if r["problem"] == prob and r["method"] == meth and r["rollback"] == "rb"),
            key=lambda r: int(r["seed"]),  # type: ignore[arg-type]
        )
        rb_fits.extend(sub)

    xs = list(range(len(rb_fits)))
    eq0_pct = [100.0 * float(r["best_G_step_eq0"]) / float(r["niters"]) for r in rb_fits]  # type: ignore[arg-type]
    eq1_pct = [100.0 * float(r["best_G_step_eq1"]) / float(r["niters"]) for r in rb_fits]  # type: ignore[arg-type]
    rkr_pct = [100.0 * float(r["rKr_gamma_positive_ratio"]) for r in rb_fits]  # type: ignore[arg-type]
    x_labels = [
        f"{SHORT_ARM[(str(r['problem']), str(r['method']))]} s{int(r['seed'])}"  # type: ignore[arg-type]
        for r in rb_fits
    ]

    ax_diag.bar(xs, eq0_pct, width=0.58, color="#dc2626", alpha=0.88, label="best_G_step = 0 (no G rollback)")
    ax_diag.bar(xs, eq1_pct, width=0.58, bottom=eq0_pct, color="#f59e0b", alpha=0.88, label="best_G_step = 1 (no G rollback)")
    ax_diag.plot(
        xs,
        rkr_pct,
        color="#1d4ed8",
        marker="o",
        markersize=5,
        linewidth=1.5,
        label="r^T K_rr gamma > 0 rate (%)",
    )
    ax_diag.axvline(2.5, color="#9ca3af", linestyle="--", lw=0.8)
    ax_diag.axvline(5.5, color="#9ca3af", linestyle="--", lw=0.8)
    ax_diag.axvline(8.5, color="#9ca3af", linestyle="--", lw=0.8)
    ax_diag.set_ylim(0, 88)
    ax_diag.set_xticks(xs, x_labels, rotation=40, ha="right", fontsize=7.8)
    ax_diag.set_ylabel("Percentage of Epochs (%)")
    ax_diag.set_title("(b) Generator Rollback Misses & NTK Ascent", loc="left", fontweight="bold")
    ax_diag.grid(axis="y", alpha=0.25, lw=0.6)
    ax_diag.legend(loc="upper center", ncol=2, fontsize=7.5, frameon=True, facecolor="white", framealpha=0.92)

    fig.text(
        0.07,
        0.93,
        "PINN-GAN Rollback Trajectories and Generator Off-by-One Audit",
        fontsize=13.5,
        fontweight="bold",
    )
    fig.text(
        0.07,
        0.875,
        "Upstream restores best_G_state only when best_G_step > 1: kle LSGAN RB misses restoration in 54.7%–59.7% of epochs across seeds 0–2",
        fontsize=9.2,
        color="#4b5563",
    )

    out = figures_dir / "pinn_gan_rollback_diagnostics.png"
    fig.savefig(
        out,
        dpi=180,
        facecolor="white",
        metadata={"Software": "matplotlib"},
    )
    plt.close(fig)
    return out


def plot_causal_ablation(
    ablation_per_fit: list[dict[str, object]],
    ablation_summary: list[dict[str, object]],
    primary_trajectories: list[dict[str, object]],
    ablation_trajectories: list[dict[str, object]],
    figures_dir: Path,
) -> Path:
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 9,
            "axes.spines.top": False,
            "axes.spines.right": False,
        }
    )
    fig, axes = plt.subplots(1, 2, figsize=(13.2, 5.4))
    fig.subplots_adjust(left=0.07, right=0.98, top=0.80, bottom=0.20, wspace=0.22)
    ax_reg, ax_traj = axes

    regimes = [
        ("norb_1x1", -0.27, "#d95f02", "o", "No-RB (1/1 baseline)"),
        ("norb_20x20", -0.09, "#2563eb", "^", "No-RB (20/20 matched)"),
        ("rb_upstream", 0.09, "#1b9e77", "s", "RB (upstream best_G > 1)"),
        ("rb_strict", 0.27, "#dc2626", "X", "RB (strict best_G >= 0)"),
    ]
    summary_map = {
        (str(r["problem"]), str(r["method"]), str(r["regime"])): r for r in ablation_summary
    }
    seed_offsets = {0: -0.024, 1: 0.0, 2: 0.024}

    for idx, (prob, meth, _lbl) in enumerate(ARM_ORDER):
        if idx > 0:
            ax_reg.axvline(idx - 0.5, color="#e5e7eb", linestyle="--", lw=0.9, zorder=1)
        for reg, x_shift, color, marker, label in regimes:
            pts = sorted(
                (
                    r
                    for r in ablation_per_fit
                    if r["problem"] == prob and r["method"] == meth and r["regime"] == reg
                ),
                key=lambda r: int(r["seed"]),  # type: ignore[arg-type]
            )
            if not pts:
                continue
            xs = [idx + x_shift + seed_offsets.get(int(r["seed"]), 0.0) for r in pts]  # type: ignore[arg-type]
            ys = [max(float(r["val_solution_mse"]), 1e-13) for r in pts]  # type: ignore[arg-type]
            ax_reg.scatter(
                xs,
                ys,
                color=color,
                marker=marker,
                s=42,
                alpha=0.9,
                edgecolors="white",
                linewidths=0.5,
                label=label if (prob, meth) == ("lap1", "gan") else None,
                zorder=4,
            )
            gm = float(summary_map[(prob, meth, reg)]["val_mse_geom_mean"])  # type: ignore[arg-type]
            ax_reg.hlines(
                gm,
                idx + x_shift - 0.06,
                idx + x_shift + 0.06,
                colors=color,
                linewidths=2.2,
                zorder=5,
            )

    ax_reg.set_yscale("log")
    ax_reg.set_ylim(1e-13, 1e-1)
    ax_reg.set_xlim(-0.5, len(ARM_ORDER) - 0.5)
    ax_reg.set_xticks(range(len(ARM_ORDER)), [lbl for _, _, lbl in ARM_ORDER])
    ax_reg.set_ylabel("Validation Solution MSE")
    ax_reg.set_title("(a) Four-Regime Causal Decomposition (Seeds 0–2)", loc="left", fontweight="bold")
    ax_reg.grid(axis="y", alpha=0.25, which="both", lw=0.6)

    handles, labels = ax_reg.get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        loc="lower center",
        ncol=4,
        bbox_to_anchor=(0.31, 0.02),
        frameon=False,
        fontsize=8.3,
    )

    # Panel (b): compare norb_20x20, rb_upstream, and rb_strict epoch curves on lap1/GAN and kle/LSGAN.
    combined_traj: list[dict[str, object]] = []
    for row in primary_trajectories:
        combined_traj.append(
            {
                **row,
                "regime": "norb_1x1" if row["rollback"] == "norb" else "rb_upstream",
            }
        )
    combined_traj.extend(ablation_trajectories)

    traj_specs = [
        ("lap1", "gan", "norb_20x20", "#2563eb", "--", "lap1 GAN: No-RB (20/20)"),
        ("lap1", "gan", "rb_upstream", "#1b9e77", "-", "lap1 GAN: RB (upstream)"),
        ("lap1", "gan", "rb_strict", "#dc2626", "-.", "lap1 GAN: RB (strict)"),
        ("kle", "lsgan", "norb_20x20", "#0284c7", ":", "kle LSGAN: No-RB (20/20)"),
        ("kle", "lsgan", "rb_strict", "#991b1b", (0, (3, 1, 1, 1)), "kle LSGAN: RB (strict)"),
    ]
    for prob, meth, reg, color, linestyle, label in traj_specs:
        for seed in (0, 1, 2):
            pts = sorted(
                (
                    r
                    for r in combined_traj
                    if r["problem"] == prob
                    and r["method"] == meth
                    and r["regime"] == reg
                    and int(r["seed"]) == seed  # type: ignore[arg-type]
                ),
                key=lambda r: int(r["epoch"]),  # type: ignore[arg-type]
            )
            ax_traj.plot(
                [int(r["epoch"]) for r in pts],  # type: ignore[arg-type]
                [max(float(r["val_mse"]), 1e-13) for r in pts],  # type: ignore[arg-type]
                color=color,
                linestyle=linestyle,
                linewidth=1.7 if seed == 0 else 1.25,
                alpha=0.92 if seed == 0 else 0.72,
                label=label if seed == 0 else None,
            )

    ax_traj.set_yscale("log")
    ax_traj.set_ylim(1e-13, 1.0)
    ax_traj.set_xlim(0, 4050)
    ax_traj.set_xlabel("Training Epoch")
    ax_traj.set_ylabel("Validation Solution MSE")
    ax_traj.set_title("(b) Matched 20/20 vs Strict-G Rollback Trajectories", loc="left", fontweight="bold")
    ax_traj.grid(alpha=0.25, which="both", lw=0.6)
    ax_traj.legend(loc="lower right", fontsize=7.6, frameon=True, facecolor="white", framealpha=0.94)

    fig.text(
        0.07,
        0.93,
        "Option C1 Causal Ablations: 20x Inner-Step Confounder & Strict G-Rollback Dependency",
        fontsize=13.2,
        fontweight="bold",
    )
    fig.text(
        0.07,
        0.875,
        "42 NVIDIA T4 fits total | Matched 20/20 no-RB eliminates kle LSGAN instability; strict G >= 0 rollback freezes optimization (78.7%–99.9% best_G_step = 0)",
        fontsize=9.0,
        color="#4b5563",
    )

    out = figures_dir / "pinn_gan_causal_ablation.png"
    fig.savefig(
        out,
        dpi=180,
        facecolor="white",
        metadata={"Software": "matplotlib"},
    )
    plt.close(fig)
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--figures-dir", type=Path, default=FIGURES)
    args = parser.parse_args()

    per_fit = read_csv(
        args.figures_dir / "pinn_gan_table2_per_fit.csv",
        integers=("seed", "niters", "best_G_step_eq0", "best_G_step_eq1", "best_G_step_ge2"),
        floats=("val_solution_mse", "val_residual_mse", "rKr_gamma_positive_ratio"),
    )
    summary = read_csv(
        args.figures_dir / "pinn_gan_table2_summary.csv",
        integers=("niters", "n_seeds", "rb_beats_norb_count"),
        floats=("published_val_mse", "val_mse_geom_mean", "res_mse_geom_mean"),
    )
    trajectories = read_csv(
        args.figures_dir / "pinn_gan_training_trajectories.csv",
        integers=("seed", "epoch", "best_G_step"),
        floats=("val_mse", "train_mse", "residual_energy"),
    )
    p1 = plot_mse_comparison(per_fit, summary, args.figures_dir)
    p2 = plot_rollback_diagnostics(per_fit, trajectories, args.figures_dir)
    print(f"Rendered {p1}")
    print(f"Rendered {p2}")

    ab_per_fit_path = args.figures_dir / "pinn_gan_causal_ablation_per_fit.csv"
    ab_summary_path = args.figures_dir / "pinn_gan_causal_ablation_summary.csv"
    ab_traj_path = args.figures_dir / "pinn_gan_causal_ablation_trajectories.csv"
    if ab_per_fit_path.is_file() and ab_summary_path.is_file() and ab_traj_path.is_file():
        ab_per_fit = read_csv(
            ab_per_fit_path,
            integers=("seed", "niters", "best_G_step_eq0", "best_G_step_eq1", "best_G_step_ge2"),
            floats=("val_solution_mse", "val_residual_mse", "rKr_gamma_positive_ratio"),
        )
        ab_summary = read_csv(
            ab_summary_path,
            integers=("niters", "n_seeds"),
            floats=("val_mse_geom_mean", "res_mse_geom_mean", "geom_ratio_vs_norb_1x1"),
        )
        ab_traj = read_csv(
            ab_traj_path,
            integers=("seed", "epoch", "best_G_step"),
            floats=("val_mse", "train_mse", "residual_energy"),
        )
        p3 = plot_causal_ablation(ab_per_fit, ab_summary, trajectories, ab_traj, args.figures_dir)
        print(f"Rendered {p3}")


if __name__ == "__main__":
    main()
