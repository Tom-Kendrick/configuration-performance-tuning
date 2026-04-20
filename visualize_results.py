import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import pandas as pd
import numpy as np
import os


def main():
    baseline_folder = "baseline_results"
    bo_folder = "bo_results"
    visualization_folder = "visualization_results"
    os.makedirs(visualization_folder, exist_ok=True)

    systems = ["7z", "Apache", "brotli", "LLVM", "PostgreSQL", "spear", "storm", "x264"]
    budget = 100

    # Load all results
    all_rs = {}
    all_bo = {}
    for system_name in systems:
        baseline_path = os.path.join(baseline_folder, f"{system_name}.csv")
        bo_path = os.path.join(bo_folder, f"{system_name}.csv")
        if not os.path.exists(baseline_path) or not os.path.exists(bo_path):
            continue
        all_rs[system_name] = pd.read_csv(baseline_path)["best_performance"].values
        all_bo[system_name] = pd.read_csv(bo_path)["best_performance"].values

    # Combined 2x4 boxplot grid
    fig, axes = plt.subplots(2, 4, figsize=(16, 8))
    axes = axes.flatten()

    rs_color = "#E07070"
    bo_color = "#70A8E0"

    for i, system_name in enumerate(systems):
        if system_name not in all_rs:
            axes[i].set_visible(False)
            continue

        ax = axes[i]
        rs = all_rs[system_name]
        bo = all_bo[system_name]

        bp = ax.boxplot(
            [rs, bo],
            labels=["RS", "BO"],
            patch_artist=True,
            medianprops={"color": "black", "linewidth": 2},
            whiskerprops={"linewidth": 1.2},
            capprops={"linewidth": 1.2},
            flierprops={"marker": "o", "markersize": 4, "alpha": 0.5},
            widths=0.5,
        )
        bp["boxes"][0].set_facecolor(rs_color)
        bp["boxes"][0].set_alpha(0.8)
        bp["boxes"][1].set_facecolor(bo_color)
        bp["boxes"][1].set_alpha(0.8)

        ax.set_title(system_name, fontsize=12, fontweight="bold", pad=6)
        ax.set_ylabel("Best Performance Found", fontsize=8)
        ax.grid(axis="y", linestyle="--", alpha=0.4)
        ax.tick_params(labelsize=9)

        # Format y-axis tick labels to avoid scientific notation where possible
        ax.yaxis.set_major_formatter(
            plt.FuncFormatter(lambda x, _: f"{x:.2e}" if abs(x) < 0.01 and x != 0 else f"{x:g}")
        )

        # Annotate improvement percentage on each subplot
        rs_mean = rs.mean()
        bo_mean = bo.mean()
        improvement = (rs_mean - bo_mean) / rs_mean * 100
        color = "green" if improvement > 0 else "red"
        ax.annotate(
            f"{improvement:+.1f}%",
            xy=(0.5, 0.97), xycoords="axes fraction",
            ha="center", va="top", fontsize=9,
            color=color, fontweight="bold"
        )

    # Shared legend
    rs_patch = mpatches.Patch(facecolor=rs_color, alpha=0.8, label="Random Search (RS)")
    bo_patch = mpatches.Patch(facecolor=bo_color, alpha=0.8, label="BO (RF Surrogate)")
    fig.legend(
        handles=[rs_patch, bo_patch],
        loc="lower center", ncol=2,
        fontsize=11, bbox_to_anchor=(0.5, -0.02),
        frameon=True
    )

    fig.suptitle(
        f"Random Search vs Bayesian Optimisation — Best Performance Found\n"
        f"(30 independent runs, budget B={budget}, lower is better, % shows mean improvement)",
        fontsize=12, y=1.01
    )

    plt.tight_layout()
    out = os.path.join(visualization_folder, "comparison_all_systems.png")
    plt.savefig(out, dpi=200, bbox_inches="tight")
    plt.close()


if __name__ == "__main__":
    main()