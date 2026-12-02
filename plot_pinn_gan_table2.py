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


if __name__ == "__main__":
    main()
