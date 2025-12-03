import os
import pickle
import hashlib
from typing import Callable, Optional, Any
from joblib import Parallel, delayed

import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.ensemble import RandomForestRegressor
from sklearn.ensemble import GradientBoostingRegressor

from afmo import get_feature_names_by_group, compute_features


def _process_series_window(col, y, window_idx, max_windows, horizon, min_train_length, meta_feature_names):
    """
    Process a single window for a single series (for parallel execution).
    Returns (features_dict, metrics_dict) or None on failure.
    """
    # Create training window: use different starting points
    start_idx = window_idx
    end_idx = len(y) - horizon - (max_windows - window_idx - 1)

    if end_idx - start_idx < min_train_length:
        return None

    y_train_window = y.iloc[start_idx:end_idx]
    y_test_window = y.iloc[end_idx:end_idx + horizon]

    if len(y_train_window) < min_train_length or len(y_test_window) < horizon:
        return None

    # Generate features for the training window
    # Infer frequency for feature computation
    try:
        freq = pd.infer_freq(y_train_window.index)
    except:
        freq = None
    features = compute_features(y_train_window, freq=freq, features=meta_feature_names)

    # Add horizon and window info as additional features
    features['horizon'] = float(horizon)
    features['series_length'] = float(len(y_train_window))
    features['window_start'] = float(start_idx)
    features['window_length'] = float(len(y_train_window))

    # Generate REAL targets using actual forecasting and metric computation
    try:
        # Use LightGBM for forecasting to get actual predictions
        from afmo.fc_models import LightGBM

        # Get forecast directly from LightGBM function
        forecast_result = LightGBM(Y=y_train_window.to_frame(), steps=horizon)

        # Extract the forecast for this specific series
        series_name = y_train_window.name if hasattr(y_train_window, 'name') else col
        if series_name in forecast_result:
            forecast_df = forecast_result[series_name]["forecast"]
        else:
            # Fallback: use the first series if name doesn't match
            first_key = next(iter(forecast_result.keys()))
            forecast_df = forecast_result[first_key]["forecast"]
        
        # Extract only the FUTURE predictions (not in-sample)
        y_pred_full = forecast_df["mean"].iloc[-horizon:]
        y_low_full = forecast_df["lower"].iloc[-horizon:]
        y_high_full = forecast_df["upper"].iloc[-horizon:]
        
        # Align with test window
        actual_test_len = len(y_test_window)
        pred_len = len(y_pred_full)
        min_len = min(actual_test_len, pred_len)
        
        if min_len == 0:
            return None
        
        # Extract aligned portions
        y_pred = y_pred_full.iloc[:min_len]
        y_low = y_low_full.iloc[:min_len]
        y_high = y_high_full.iloc[:min_len]
        y_test_aligned = y_test_window.iloc[:min_len]

        # Compute actual metrics using the real metric functions
        from afmo import fc_metrics_predictability, fc_metrics_effectiveness
        from afmo.core.registry import FC_METRICS_PREDICTABILITY, FC_METRICS_EFFECTIVENESS

        metrics = {}

        # Compute predictability metrics
        for metric_name in FC_METRICS_PREDICTABILITY.keys():
            try:
                metric_func = FC_METRICS_PREDICTABILITY[metric_name]
                metric_value = metric_func(
                    y_true=y_test_aligned,
                    y_pred=y_pred,
                    y_past=y_train_window,
                    y_low=y_low,
                    y_high=y_high
                )
                if isinstance(metric_value, dict):
                    metric_value = list(metric_value.values())[0]
                metrics[metric_name] = float(metric_value)
            except Exception:
                metrics[metric_name] = np.nan

        # Compute effectiveness metrics
        for metric_name in FC_METRICS_EFFECTIVENESS.keys():
            try:
                metric_func = FC_METRICS_EFFECTIVENESS[metric_name]
                metric_value = metric_func(
                    y_true=y_test_aligned,
                    y_pred=y_pred,
                    y_past=y_train_window,
                    y_low=y_low,
                    y_high=y_high
                )
                if isinstance(metric_value, dict):
                    metric_value = list(metric_value.values())[0]
                metrics[metric_name] = float(metric_value)
            except Exception:
                metrics[metric_name] = np.nan

        # Only return if we have valid metrics
        if not all(np.isnan(v) for v in metrics.values()):
            return (features, metrics)

    except Exception:
        pass
    
    return None


def train_and_save_meta_model(
        data: pd.DataFrame,
        target_model_family: str,
        target_output_name: str,
        horizon: int = 12,
        ground_truth_mode: str = "fast",
        n_windows: int = 3,
        n_jobs: int = -1,
        progress_callback: Optional[Callable] = None,
        model_path: Optional[str] = None
) -> dict:
    """
    Train and save a meta-model for forecasting.

    Parameters:
    - data: The input data for training the meta-model.
    - target_model_family: The family of the target model.
    - target_output_name: The name of the target output.
    - horizon: Forecast horizon for the meta-model.
    - ground_truth_mode: "fast" for sim_cv, "accurate" for rolling_cv.
    - n_windows: Number of windows for target generation per series.
    - n_jobs: Number of parallel jobs (-1 = all cores).
    - progress_callback: Optional callback function to report progress.

    Returns:
    - A dictionary containing the results of the training process.
    """
    if progress_callback:
        progress_callback(0, 1, "Step 1/3: Generating training data (parallel)...")

    num_columns = len(data.columns)
    meta_feature_names = get_feature_names_by_group('meta_learning')
    min_train_length = horizon * 2

    print(f"Generating training data for {num_columns} series with horizon {horizon} (using {n_jobs} jobs)...")

    # Prepare tasks: (col, y, window_idx, max_windows, horizon, min_train_length, features)
    tasks = []
    for i, col in enumerate(data.columns):
        y = data[col].dropna()
        if y.empty or len(y) < horizon * 3:
            continue

        max_windows = min(n_windows, len(y) - min_train_length - horizon)
        for window_idx in range(max_windows):
            tasks.append((col, y, window_idx, max_windows, horizon, min_train_length, meta_feature_names))

    if not tasks:
        return {"error": "No valid training data generated"}

    # Execute in parallel with progress tracking
    print(f"Processing {len(tasks)} windows across {num_columns} series...")
    
    results = Parallel(n_jobs=n_jobs, verbose=10)(
        delayed(_process_series_window)(*task) for task in tasks
    )

    # Filter out None results and split into features/metrics
    all_features_list = []
    all_metrics_list = []
    for result in results:
        if result is not None:
            features, metrics = result
            all_features_list.append(features)
            all_metrics_list.append(metrics)

    if not all_features_list or not all_metrics_list:
        return {"error": "No valid training data generated"}

    X_meta = pd.DataFrame(all_features_list)
    y_meta = pd.DataFrame(all_metrics_list)

    if progress_callback:
        progress_callback(1, 1, "Step 2/3: Training regression models...")

    # Create dataset fingerprint for caching
    dataset_fingerprint = hashlib.md5(pd.util.hash_pandas_object(data).values).hexdigest()[:16]

    trained_models_bundle: dict[str, Any] = {
        '__meta__': {
            'feature_names': X_meta.columns.tolist(),
            'trained_on_model': target_model_family,
            'horizon': horizon,
            'dataset_fingerprint': dataset_fingerprint,
            'bundle_version': '1.0',
            'feature_scaler': StandardScaler().fit(X_meta)
        }
    }

    # Store residual quantiles as fallback
    residual_quantiles = {}
    results = {}

    # Debug: show training data info
    print(f"Training data shape: X_meta={X_meta.shape}, y_meta={y_meta.shape}")
    print(f"Available metrics: {list(y_meta.columns)}")
    print(f"Number of training samples: {len(X_meta)}")

    for metric_name in y_meta.columns:
        current_y = y_meta[metric_name]
        valid_indices = current_y.dropna().index
        y_filtered = current_y.loc[valid_indices]
        X_filtered = X_meta.loc[valid_indices]

        print(f"Metric {metric_name}: {len(y_filtered)} valid samples")

        if len(y_filtered) < 5:
            print(f"Warning: Skipping {metric_name} - insufficient samples ({len(y_filtered)} < 5)")
            continue

        X_train, X_test, y_train, y_test = train_test_split(
            X_filtered, y_filtered, test_size=0.2, random_state=42
        )

        # Train mean regressor (no scaler for RF)
        pipeline_mean = Pipeline(steps=[
            ('imputer', SimpleImputer(strategy='mean')),
            ('regressor', RandomForestRegressor(n_estimators=100, random_state=42, n_jobs=-1))
        ])
        pipeline_mean.fit(X_train, y_train)
        r2_score = pipeline_mean.score(X_test, y_test)
        results[f'r2_{metric_name}'] = r2_score
        trained_models_bundle[metric_name] = pipeline_mean
        print(f"  - Trained mean regressor for {metric_name}, R² = {r2_score:.4f}")

        # Train quantile regressors for intervals
        try:
            # For lower quantile (0.05)
            pipeline_q05 = Pipeline(steps=[
                ('imputer', SimpleImputer(strategy='mean')),
                ('scaler', StandardScaler()),
                ('regressor', GradientBoostingRegressor(
                    loss='quantile', alpha=0.05, n_estimators=100, random_state=42
                ))
            ])
            pipeline_q05.fit(X_train, y_train)
            trained_models_bundle[f'{metric_name}__q05'] = pipeline_q05

            # For upper quantile (0.95)
            pipeline_q95 = Pipeline(steps=[
                ('imputer', SimpleImputer(strategy='mean')),
                ('scaler', StandardScaler()),
                ('regressor', GradientBoostingRegressor(
                    loss='quantile', alpha=0.95, n_estimators=100, random_state=42
                ))
            ])
            pipeline_q95.fit(X_train, y_train)
            trained_models_bundle[f'{metric_name}__q95'] = pipeline_q95
            print(f"  - Trained quantile regressors for {metric_name}")
        except Exception as e:
            print(f"Warning: Failed to train quantile regressors for {metric_name}: {e}")
            y_pred = pipeline_mean.predict(X_train)
            residuals = y_train - y_pred
            residual_quantiles[metric_name] = (
                np.quantile(residuals, 0.05),
                np.quantile(residuals, 0.95)
            )

    # Store residual quantiles in metadata
    if residual_quantiles:
        trained_models_bundle['__meta__']['residual_quantiles'] = residual_quantiles

    if progress_callback:
        progress_callback(1, 1, "Step 3/3: Saving model...")

    # Use provided model_path or create a temporary one
    if model_path is None:
        import tempfile
        model_dir = tempfile.gettempdir()
        os.makedirs(model_dir, exist_ok=True)
        model_path = os.path.join(model_dir, f"meta_model_{target_model_family}_h{horizon}_{os.getpid()}.pkl")
    else:
        os.makedirs(os.path.dirname(model_path), exist_ok=True)

    with open(model_path, "wb") as f:
        pickle.dump(trained_models_bundle, f)

    print(f"Model saved to: {model_path}")

    results['model_path'] = model_path
    results['horizon'] = horizon
    results['trained_on_model'] = target_model_family
    return results
