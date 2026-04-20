import pandas as pd
import numpy as np
import os
from sklearn.ensemble import RandomForestRegressor

N_TREES = 50 # Number of trees in the Random Forest surrogate


# Define the Bayesian Optimisation search function
def bo_search(file_path, budget):
    # Load the dataset
    data = pd.read_csv(file_path)

    # Identify the columns for configurations and performance
    config_columns = data.columns[:-1]
    performance_column = data.columns[-1]

    init_samples = max(10, budget // 5)

    # Pre-extract full configuration and performance arrays for fast lookup
    X_all = data[config_columns].values
    y_all = data[performance_column].values

    # Initialize the best solution and performance
    best_performance = np.inf
    best_solution = []

    # Track which dataset indices have already been measured
    observed_indices = set()
    X_observed = []
    y_observed = []

    measurements = 0

    # Stage 1: Random warm-up
    while measurements < init_samples:
        # Randomly sample a configuration
        sampled_config = [int(np.random.choice(data[col].unique())) for col in config_columns]

        # Check if the configuration exists in the dataset
        # Create a Pandas Series from the sampled configuration and match it against all rows in the dataset
        # The .all(axis=1) ensures that the match is applied across all configuration columns
        matched_row = data.loc[(data[config_columns] == pd.Series(sampled_config, index=config_columns)).all(axis=1)]

        if matched_row.empty:
            # Invalid configuration
            continue

        idx = matched_row.index[0]
        if idx in observed_indices:
            # Already measured
            continue

        performance = matched_row[performance_column].iloc[0]
        observed_indices.add(idx)
        X_observed.append(X_all[idx])
        y_observed.append(performance)
        measurements += 1

        if performance < best_performance:
            best_performance = performance
            best_solution = sampled_config

    # Stage 2: Surrogate-guided search
    while measurements < budget:
        # Train a Random Forest surrogate on all observations so far
        surrogate = RandomForestRegressor(
            n_estimators=N_TREES,
            n_jobs=-1
        )
        surrogate.fit(np.array(X_observed), np.array(y_observed))

        # Get per-tree predictions for every configuration in the dataset
        # (N_TREES, num_configs)
        tree_predictions = np.array([
            tree.predict(X_all) for tree in surrogate.estimators_
        ])

        # Compute mean and uncertainty (std across trees) for each configuration
        predicted_mean = tree_predictions.mean(axis=0)
        predicted_std = tree_predictions.std(axis=0)

        # Compute Expected Improvement: exploitation + exploration
        # Higher EI = more promising candidate to measure next
        ei_scores = (best_performance - predicted_mean) + predicted_std

        # Zero out already observed configurations so doesnt measure again
        for idx in observed_indices:
            ei_scores[idx] = -np.inf

        # Select the configuration with the highest EI score
        best_idx = int(np.argmax(ei_scores))
        performance = y_all[best_idx]

        observed_indices.add(best_idx)
        X_observed.append(X_all[best_idx])
        y_observed.append(performance)
        measurements += 1

        if performance < best_performance:
            best_performance = performance
            best_solution = list(X_all[best_idx])

    return [int(x) for x in best_solution], best_performance


# Main function to test on multiple datasets with 30 repeated runs
def main():
    datasets_folder = "datasets"
    output_folder = "bo_results"
    os.makedirs(output_folder, exist_ok=True)

    budget = 100
    num_repeats = 30

    for file_name in sorted(os.listdir(datasets_folder)):
        if not file_name.endswith(".csv"):
            continue

        file_path = os.path.join(datasets_folder, file_name)
        system_name = file_name.split(".")[0]

        best_performances = []

        for repeat in range(num_repeats):
            _, best_performance = bo_search(file_path, budget)
            best_performances.append(best_performance)
            print(f"  {system_name} repeat {repeat + 1}/{num_repeats}: {best_performance:.4f}")

        # Save the best performance per repeat for statistical analysis
        output_file = os.path.join(output_folder, f"{system_name}.csv")
        results_df = pd.DataFrame({
            "repeat": list(range(num_repeats)),
            "best_performance": best_performances
        })
        results_df.to_csv(output_file, index=False)

        print(f"System: {system_name}")
        print(f"  Mean Best Performance: {np.mean(best_performances):.4f}")
        print(f"  Std Dev:               {np.std(best_performances):.4f}")


if __name__ == "__main__":
    main()