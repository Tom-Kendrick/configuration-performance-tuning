import pandas as pd
import numpy as np
import os
from scipy import stats

def vargha_delaney_a12(x, y):
    wins = sum(1 for xi in x for yj in y if xi < yj)
    ties = sum(1 for xi in x for yj in y if xi == yj)
    return (wins + 0.5 * ties) / (len(x) * len(y))


def effect_size_label(a12):
    diff = abs(a12 - 0.5)
    if diff < 0.06:
        return "negligible"
    elif diff < 0.14:
        return "small"
    elif diff < 0.21:
        return "medium"
    else:
        return "large"


def main():
    baseline_folder = "baseline_results"
    bo_folder = "bo_results"
    output_folder = "analysis_results"
    os.makedirs(output_folder, exist_ok=True)

    systems = ["7z", "Apache", "brotli", "LLVM", "PostgreSQL", "spear", "storm", "x264"]

    summary_rows = []

    for system_name in systems:
        baseline_path = os.path.join(baseline_folder, f"{system_name}.csv")
        bo_path = os.path.join(bo_folder, f"{system_name}.csv")

        if not os.path.exists(baseline_path):
            print(f"  WARNING: Missing baseline results for {system_name}, skipping.")
            continue
        if not os.path.exists(bo_path):
            print(f"  WARNING: Missing BO results for {system_name}, skipping.")
            continue

        rs_results = pd.read_csv(baseline_path)["best_performance"].values
        bo_results = pd.read_csv(bo_path)["best_performance"].values

        try:
            _, p_value = stats.mannwhitneyu(bo_results, rs_results, alternative="less")
        except ValueError:
            p_value = 1.0

        a12 = vargha_delaney_a12(bo_results, rs_results)
        mean_improvement_pct = (rs_results.mean() - bo_results.mean()) / rs_results.mean() * 100
        median_improvement_pct = (np.median(rs_results) - np.median(bo_results)) / np.median(rs_results) * 100 if np.median(rs_results) != 0 else 0.0

        significant = "Yes" if (p_value < 0.05 and median_improvement_pct > 0) else "No"

        summary_rows.append({
            "System":              system_name,
            "RS Mean":             round(rs_results.mean(), 4),
            "RS Median":           round(np.median(rs_results), 4),
            "RS Std":              round(rs_results.std(), 4),
            "BO Mean":             round(bo_results.mean(), 4),
            "BO Median":           round(np.median(bo_results), 4),
            "BO Std":              round(bo_results.std(), 4),
            "Mean Improvement%":   round(mean_improvement_pct, 2),
            "Median Improvement%": round(median_improvement_pct, 2),
            "p-value":             round(p_value, 4),
            "Significant":         significant,
            "A12":                 round(a12, 3),
            "Effect Size":         effect_size_label(a12),
        })

    summary_df = pd.DataFrame(summary_rows)
    summary_df.to_csv(os.path.join(output_folder, "summary_table.csv"), index=False)

    # Print results table to console for my own viewing
    print(f"\n{'System':<12} {'RS Mean':>10} {'RS Med':>10} {'RS Std':>8} "
          f"{'BO Mean':>10} {'BO Med':>10} {'BO Std':>8} "
          f"{'Mean Imp%':>10} {'Med Imp%':>9} {'p-value':>8} {'Sig?':>5} {'A12':>6} {'Effect':>10}")
    print("-" * 130)
    for _, row in summary_df.iterrows():
        print(f"{row['System']:<12} {row['RS Mean']:>10.4f} {row['RS Median']:>10.4f} "
              f"{row['RS Std']:>8.4f} {row['BO Mean']:>10.4f} {row['BO Median']:>10.4f} "
              f"{row['BO Std']:>8.4f} {row['Mean Improvement%']:>9.2f}% "
              f"{row['Median Improvement%']:>8.2f}% "
              f"{row['p-value']:>8.4f} {row['Significant']:>5} "
              f"{row['A12']:>6.3f} {row['Effect Size']:>10}")

    print(f"\nSaved: {os.path.join(output_folder, 'summary_table.csv')}")


if __name__ == "__main__":
    main()