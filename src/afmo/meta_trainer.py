import os
import pickle
from typing import Callable, Optional

import pandas as pd

from afmo import get_feature_names_by_group, compute_features
from afmo.predictors import get_pred_values


def train_and_save_meta_model(
        data: pd.DataFrame,
        target_model_family: str,
        target_output_name: str,
        progress_callback: Optional[Callable] = None
) -> dict:
    """
    Train and save a meta-model for forecasting.

    Parameters:
    - data: The input data for training the meta-model.
    - target_model_family: The family of the target model.
    - target_output_name: The name of the target output.
    - progress_callback: Optional callback function to report progress. (e.g. for UI updates)

    Returns:
    - A dictionary containing the results of the training process. (e.g. R2 scores)
    """
    if progress_callback:
        progress_callback(0, 1, "Step 1/3: Generating training data...")

    all_features_list = []
    all_metrics_list = []
    num_columns = len(data.columns)
    meta_feature_names = get_feature_names_by_group('meta_learning')

    for i, col in enumerate(data.columns):
        if progress_callback:
            progress_callback(i + 1, num_columns, f"Processing column {i + 1}/{num_columns}...")

        y = data[col].dropna()
        if y.empty:
            continue

        # Generate features and metrics for the column
        features = compute_features(y, features=meta_feature_names)
        all_features_list.append(features)

        eval_results, _ = get_pred_values(
            name="rolling_cv",  # TODO: Determine if it takes too long
            y=y,
            model_name=target_model_family,
            model_params={},
            fc_horizon=12  # TODO: Move magic number out
        )
        metrics = {m: r.iloc[0] for m, r in eval_results.items() if not r.empty}
        all_metrics_list.append(metrics)

    x_meta = pd.DataFrame(all_features_list)
    y_meta = pd.DataFrame(all_metrics_list)

    if progress_callback:
        progress_callback(1, 1, "Step 2/3: Training regression models...")

    trained_models_bundle = {
        '__meta__': {'feature_names': x_meta.columns.tolist(), 'trained_on_model': target_model_family}
    }
    results = {}
    for metric_name in y_meta.columns:
        # TODO: trainings pipeline for each metric
        continue

    if progress_callback:
        progress_callback(1, 1, "Step 3/3: Saving model...")

    os.makedirs("app/models/meta", exist_ok=True)
    model_path = os.path.join("app/models/meta", f"{target_output_name}.pkl")
    with open(model_path, "wb") as f:
        # see PY-81830
        # noinspection PyTypeChecker
        pickle.dump(trained_models_bundle, f)

    results['model_path'] = model_path
    return results
