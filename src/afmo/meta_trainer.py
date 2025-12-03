import os
import pickle
import hashlib
import warnings
from typing import Callable, Optional, Any
from joblib import Parallel, delayed

import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split, GroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.ensemble import RandomForestRegressor
from sklearn.ensemble import GradientBoostingRegressor

from afmo import get_feature_names_by_group, compute_features

# Suppress known warnings from dependencies
warnings.filterwarnings('ignore', category=UserWarning, module='tsfresh')
warnings.filterwarnings('ignore', category=RuntimeWarning, module='sklearn.decomposition._pca')
warnings.filterwarnings('ignore', category=RuntimeWarning, module='sklearn.utils.extmath')


def _process_series_window(col, y, window_idx, max_windows, horizon, min_train_length, meta_feature_names, target_model_family="LightGBM"):
    """
    Process a single window for a single series (for parallel execution).
    Returns (features_dict, metrics_dict, series_id) or None on failure.
    
    Parameters
    ----------
    target_model_family : str
        The forecast model to use for generating ground-truth metrics.
        Must be a registered model in FC_MODELS (e.g., "LightGBM", "AUTOARIMA", "ETS").
    """
    # Suppress warnings in parallel workers
    import warnings
    warnings.filterwarnings('ignore', category=UserWarning, module='tsfresh')
    warnings.filterwarnings('ignore', category=RuntimeWarning, module='sklearn')
    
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
        # Use the specified target model for forecasting (not hardcoded LightGBM)
        from afmo.fc_models import get_fc_results

        # Get forecast using the dynamically specified model
        forecast_result = get_fc_results(Y=y_train_window.to_frame(), name=target_model_family, steps=horizon)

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
        # Include series_id (col) for GroupKFold support
        if not all(np.isnan(v) for v in metrics.values()):
            return (features, metrics, col)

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
    num_columns = len(data.columns)
    meta_feature_names = get_feature_names_by_group('meta_learning')
    min_train_length = horizon * 2

    print(f"Generating training data for {num_columns} series with horizon {horizon} (using {n_jobs} jobs)...")

    # Step 1.1: Prepare tasks
    if progress_callback:
        progress_callback(0, 100, "Step 1/3: Preparing tasks...")
    
    tasks = []
    for i, col in enumerate(data.columns):
        y = data[col].dropna()
        if y.empty or len(y) < horizon * 3:
            continue

        max_windows = min(n_windows, len(y) - min_train_length - horizon)
        for window_idx in range(max_windows):
            # Include target_model_family for dynamic model loading
            tasks.append((col, y, window_idx, max_windows, horizon, min_train_length, meta_feature_names, target_model_family))
        
        # Update progress during task preparation
        if progress_callback and num_columns > 0:
            progress = min(5, int((i + 1) / num_columns * 5))
            progress_callback(progress, 100, f"Step 1/3: Preparing tasks ({i+1}/{num_columns} series)...")

    if not tasks:
        return {"error": "No valid training data generated"}

    # Step 1.2: Execute in parallel with progress tracking
    if progress_callback:
        progress_callback(5, 100, f"Step 1/3: Processing {len(tasks)} windows (this may take a while)...")
    
    print(f"Processing {len(tasks)} windows across {num_columns} series...")
    import time
    start_time = time.time()
    
    # Use joblib's verbose mode for console progress (shows progress every batch)
    # verbose=10 shows progress every 10 tasks, which is good for visibility
    batch_size = max(1, len(tasks) // 20)  # Show progress roughly every 5%
    verbose_level = 10 if len(tasks) > 10 else 1
    
    # Execute in parallel with verbose progress output
    # Use threading backend to avoid LightGBM/sklearn pickling issues across processes
    results = Parallel(n_jobs=n_jobs, verbose=verbose_level, batch_size=batch_size, prefer="threads")(
        delayed(_process_series_window)(*task) for task in tasks
    )
    
    elapsed_total = time.time() - start_time
    print(f"  Completed {len(tasks)} windows in {int(elapsed_total)}s")
    
    # Update progress after parallel execution completes
    if progress_callback:
        progress_callback(85, 100, f"Step 1/3: Processed {len(tasks)} windows...")

    # Step 1.3: Collect results
    if progress_callback:
        progress_callback(85, 100, "Step 1/3: Collecting results...")
    
    all_features_list = []
    all_metrics_list = []
    all_series_ids = []  # Track series IDs for GroupKFold
    for result in results:
        if result is not None:
            features, metrics, series_id = result
            all_features_list.append(features)
            all_metrics_list.append(metrics)
            all_series_ids.append(series_id)
    
    if progress_callback:
        progress_callback(90, 100, f"Step 1/3: Generated {len(all_features_list)} training samples")

    if not all_features_list or not all_metrics_list:
        return {"error": "No valid training data generated"}

    X_meta = pd.DataFrame(all_features_list)
    y_meta = pd.DataFrame(all_metrics_list)
    series_ids = np.array(all_series_ids)  # Convert to numpy for GroupKFold

    if progress_callback:
        progress_callback(90, 100, "Step 2/3: Training regression models...")

    # Filter out features that are all NaN (these can't be imputed and cause warnings)
    # Keep track of which features were dropped
    valid_features = X_meta.columns[X_meta.notna().any(axis=0)].tolist()
    dropped_features = [col for col in X_meta.columns if col not in valid_features]
    
    if dropped_features:
        print(f"Note: Dropping {len(dropped_features)} features with no valid values: {dropped_features[:5]}{'...' if len(dropped_features) > 5 else ''}")
        X_meta = X_meta[valid_features]

    # Create dataset fingerprint for caching
    dataset_fingerprint = hashlib.md5(pd.util.hash_pandas_object(data).values).hexdigest()[:16]

    # Compute feature statistics for OOD detection (Schritt 3)
    feature_stats = {}
    for col in X_meta.columns:
        col_data = X_meta[col].dropna()
        if len(col_data) > 0:
            feature_stats[col] = {
                'mean': float(col_data.mean()),
                'std': float(col_data.std()) if len(col_data) > 1 else 0.0,
                'q01': float(col_data.quantile(0.01)),
                'q99': float(col_data.quantile(0.99)),
            }

    trained_models_bundle: dict[str, Any] = {
        '__meta__': {
            'feature_names': valid_features,  # Store only valid features
            'dropped_features': dropped_features,  # Track what was dropped
            'trained_on_model': target_model_family,
            'horizon': horizon,
            'dataset_fingerprint': dataset_fingerprint,
            'bundle_version': '1.1',  # Updated version for new features
            'feature_scaler': StandardScaler().fit(X_meta),
            'feature_stats': feature_stats,  # For OOD detection
            'series_ids': list(set(series_ids)),  # Unique series used in training
            'n_series': len(set(series_ids)),  # Number of unique series
            'cv_method': 'GroupKFold',  # Document the CV method used
        }
    }

    # Store residual quantiles as fallback
    residual_quantiles = {}
    results = {}

    # Debug: show training data info
    print(f"Training data shape: X_meta={X_meta.shape}, y_meta={y_meta.shape}")
    print(f"Available metrics: {list(y_meta.columns)}")
    print(f"Number of training samples: {len(X_meta)}")

    total_metrics = len(y_meta.columns)
    for metric_idx, metric_name in enumerate(y_meta.columns):
        current_y = y_meta[metric_name]
        valid_indices = current_y.dropna().index
        y_filtered = current_y.loc[valid_indices]
        X_filtered = X_meta.loc[valid_indices]

        print(f"Metric {metric_name}: {len(y_filtered)} valid samples")
        
        # Update progress during metric training
        if progress_callback and total_metrics > 0:
            progress_pct = 90 + int((metric_idx + 1) / total_metrics * 8)
            progress_callback(progress_pct, 100, f"Step 2/3: Training {metric_name} ({metric_idx+1}/{total_metrics})...")

        if len(y_filtered) < 5:
            print(f"Warning: Skipping {metric_name} - insufficient samples ({len(y_filtered)} < 5)")
            continue

        # Get series_ids for the filtered indices (for GroupKFold)
        series_ids_filtered = series_ids[valid_indices]
        
        # Use GroupKFold to prevent data leakage (windows from same series in train AND test)
        unique_series = np.unique(series_ids_filtered)
        n_splits = min(5, len(unique_series))  # Can't have more splits than unique series
        
        if n_splits < 2:
            # Not enough series for cross-validation, use simple train/test split
            print(f"  Warning: Only {len(unique_series)} unique series, using simple split")
            X_train, X_test, y_train, y_test = train_test_split(
                X_filtered, y_filtered, test_size=0.2, random_state=42
            )
            train_valid_cols = X_train.columns[X_train.notna().any(axis=0)].tolist()
            X_train = X_train[train_valid_cols]
            X_test = X_test[train_valid_cols]
            
            pipeline_mean = Pipeline(steps=[
                ('imputer', SimpleImputer(strategy='mean')),
                ('regressor', RandomForestRegressor(n_estimators=100, random_state=42, n_jobs=-1))
            ])
            pipeline_mean.fit(X_train, y_train)
            r2_score = pipeline_mean.score(X_test, y_test)
        else:
            # Use GroupKFold for proper cross-validation without series leakage
            gkf = GroupKFold(n_splits=n_splits)
            cv_r2_scores = []
            
            for train_idx, test_idx in gkf.split(X_filtered, y_filtered, groups=series_ids_filtered):
                X_train = X_filtered.iloc[train_idx]
                X_test = X_filtered.iloc[test_idx]
                y_train = y_filtered.iloc[train_idx]
                y_test = y_filtered.iloc[test_idx]
                
                # Filter columns that are all NaN in training set
                train_valid_cols = X_train.columns[X_train.notna().any(axis=0)].tolist()
                X_train_fold = X_train[train_valid_cols]
                X_test_fold = X_test[train_valid_cols]
                
                pipeline_fold = Pipeline(steps=[
                    ('imputer', SimpleImputer(strategy='mean')),
                    ('regressor', RandomForestRegressor(n_estimators=100, random_state=42, n_jobs=-1))
                ])
                pipeline_fold.fit(X_train_fold, y_train)
                fold_r2 = pipeline_fold.score(X_test_fold, y_test)
                cv_r2_scores.append(fold_r2)
            
            r2_score = np.mean(cv_r2_scores)
            results[f'cv_r2_scores_{metric_name}'] = cv_r2_scores
            
            # Train final model on all data
            train_valid_cols = X_filtered.columns[X_filtered.notna().any(axis=0)].tolist()
            X_train = X_filtered[train_valid_cols]
            y_train = y_filtered
            X_test = X_train  # For quantile regressor training
            y_test = y_train

        # Train final mean regressor on all filtered data
        X_final = X_filtered[train_valid_cols]
        y_final = y_filtered
        
        pipeline_mean = Pipeline(steps=[
            ('imputer', SimpleImputer(strategy='mean')),
            ('regressor', RandomForestRegressor(n_estimators=100, random_state=42, n_jobs=-1))
        ])
        pipeline_mean.fit(X_final, y_final)
        
        results[f'r2_{metric_name}'] = r2_score
        trained_models_bundle[metric_name] = pipeline_mean
        cv_info = f"(GroupKFold, {n_splits} folds)" if n_splits >= 2 else "(simple split)"
        print(f"  - Trained mean regressor for {metric_name}, R² = {r2_score:.4f} {cv_info}")

        # Train quantile regressors for intervals on final training data
        try:
            # For lower quantile (0.05)
            pipeline_q05 = Pipeline(steps=[
                ('imputer', SimpleImputer(strategy='mean')),
                ('scaler', StandardScaler()),
                ('regressor', GradientBoostingRegressor(
                    loss='quantile', alpha=0.05, n_estimators=100, random_state=42
                ))
            ])
            pipeline_q05.fit(X_final, y_final)
            trained_models_bundle[f'{metric_name}__q05'] = pipeline_q05

            # For upper quantile (0.95)
            pipeline_q95 = Pipeline(steps=[
                ('imputer', SimpleImputer(strategy='mean')),
                ('scaler', StandardScaler()),
                ('regressor', GradientBoostingRegressor(
                    loss='quantile', alpha=0.95, n_estimators=100, random_state=42
                ))
            ])
            pipeline_q95.fit(X_final, y_final)
            trained_models_bundle[f'{metric_name}__q95'] = pipeline_q95
            print(f"  - Trained quantile regressors for {metric_name}")
        except Exception as e:
            print(f"Warning: Failed to train quantile regressors for {metric_name}: {e}")
            y_pred = pipeline_mean.predict(X_final)
            residuals = y_final - y_pred
            residual_quantiles[metric_name] = (
                np.quantile(residuals, 0.05),
                np.quantile(residuals, 0.95)
            )

    # Store residual quantiles in metadata
    if residual_quantiles:
        trained_models_bundle['__meta__']['residual_quantiles'] = residual_quantiles

    if progress_callback:
        progress_callback(98, 100, "Step 3/3: Saving model...")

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
    
    if progress_callback:
        progress_callback(100, 100, "Training completed!")

    results['model_path'] = model_path
    results['horizon'] = horizon
    results['trained_on_model'] = target_model_family
    return results
