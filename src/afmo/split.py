import numpy as np
import pandas as pd

def cut_last_non_na(
    df: pd.DataFrame,
    cut_len: int,
    inplace: bool = False,
) -> pd.DataFrame:
    """
    Set the last `cut_len` non-NaN values in each column of `df` to NaN.

    Parameters
    ----------
    df : pd.DataFrame
        Input DataFrame.
    cut_len : int
        Number of last non-NaN values per column to set to NaN.
    inplace : bool, optional
        If True, modify `df` in place and also return it.
        If False (default), work on a copy and return the modified copy.

    Returns
    -------
    pd.DataFrame
        DataFrame with the last `cut_len` non-NaN values per column set to NaN.
    """
    if cut_len <= 0:
        return df if inplace else df.copy()

    if not inplace:
        df = df.copy()

    for col in df.columns:
        non_na_idx = df.index[df[col].notna()]
        if len(non_na_idx) == 0:
            continue

        tail_idx = non_na_idx[-cut_len:]
        df.loc[tail_idx, col] = pd.NA

    return df

def split_windows(
    df: pd.DataFrame,
    n: int,
    window_length: int = 104,
    fallback_length: int = 104,
    sep: str = "_",
    trim_edge_nans: bool = True,
) -> pd.DataFrame:
    """
    Split each time series (each column) into n overlapping windows.

    Windows are created with the requested `window_length` when possible.
    If `window_length` is too long to yield n distinct windows, the function tries to
    shorten the window length down to (but not below) `fallback_length`.
    Only if even `fallback_length` is too long to yield n distinct windows, we switch to
    5 distinct windows with window length L = T - 5 (no duplicated windows).
    """

    if n <= 0:
        raise ValueError("`n` must be >= 1.")
    if window_length <= 0:
        raise ValueError("`window_length` must be >= 1.")
    if fallback_length is not None and fallback_length <= 0:
        raise ValueError("`fallback_length` must be >= 1 if provided.")
    if df is None or df.empty:
        return pd.DataFrame(index=df.index if df is not None else None)

    blocks = []

    for col in df.columns:
        s_original = df[col].astype(float)

        # Determine the working series for windowing (per series)
        if trim_edge_nans:
            mask = s_original.notna()
            if not mask.any():
                # Entire series is NaN: produce n all-NaN windows
                for i in range(n):
                    out = pd.Series(index=df.index, dtype=float, name=f"{col}{sep}{i}")
                    blocks.append(out.to_frame())
                continue

            first_idx = mask.idxmax()
            last_idx = mask.iloc[::-1].idxmax()
            s_valid = s_original.loc[first_idx:last_idx]
        else:
            s_valid = s_original

        T = len(s_valid)

        if T == 0:
            # No valid data: produce n all-NaN windows
            for i in range(n):
                out = pd.Series(index=df.index, dtype=float, name=f"{col}{sep}{i}")
                blocks.append(out.to_frame())
            continue

        # --- Length selection (fallback used if window_length is too long for n distinct windows) ---
        L_req = min(int(window_length), T)
        L = max(1, L_req)

        n_out = n  # per-series output window count
        fallback_of_fallback = False  # indicates: fallback_length still too long for n windows -> force 5 windows

        if fallback_length is not None:
            fb = int(fallback_length)

            # If we cannot obtain n distinct windows with the requested length,
            # try shortening down to enable n windows, but never below fallback_length.
            if (T - L_req + 1) < n:
                if T >= fb:
                    # If even fallback_length cannot yield n windows, switch to 5 distinct windows.
                    # Condition: even with L = fb -> (T - fb + 1) < n.
                    if (T - fb + 1) < n:
                        n_out = min(n, 5)
                        L = max(1, T - n_out)  # for 5 windows: L = T - 5
                        L = min(L, T)
                        fallback_of_fallback = True
                    else:
                        # Normal fallback behavior: shorten as needed, but do not go below fb.
                        L = max(fb, T - n + 1)
                        # Never make windows longer than the originally requested feasible length.
                        L = min(L, L_req)
                        L = max(1, min(L, T))
                else:
                    # Series shorter than fb: also switch to 5 distinct windows with L = T - 5.
                    n_out = min(n, 5)
                    L = max(1, T - n_out)
                    L = min(L, T)
                    fallback_of_fallback = True

        else:
            # Original behavior (no fallback): ensure at least 2 windows fit if possible.
            while L > 1 and (T - L + 1) < 2:
                L -= 1

        # Now compute how many distinct windows are actually possible with the chosen length
        max_windows_possible = max(1, T - L + 1)

        # Reduce the number of windows only if even fallback length cannot yield n distinct windows
        # (but do NOT override the fallback-of-fallback "5 windows" decision)
        if (
            fallback_length is not None
            and (T - L_req + 1) < n
            and max_windows_possible < n
            and not fallback_of_fallback
        ):
            n_out = max_windows_possible

        # How many distinct windows we really use (cannot exceed n_out)
        distinct = min(max_windows_possible, n_out)

        # IMPORTANT: never duplicate windows -> only build distinct windows
        n_out = distinct

        # Compute start indices for these distinct windows so that
        # the last window ends at the last valid observation.
        if max_windows_possible == 1:
            start_indices = [T - L]
        else:
            if distinct == max_windows_possible:
                start_indices = list(range(0, T - L + 1))
            else:
                start_indices = []
                if distinct == 1:
                    start_indices = [T - L]
                else:
                    step = (T - L) / (distinct - 1)
                    for i in range(distinct):
                        if i == 0:
                            start = 0
                        elif i == distinct - 1:
                            start = T - L
                        else:
                            start = int(np.floor(i * step))
                        start_indices.append(start)

        # Build n_out windows (no repetition)
        for i in range(n_out):
            start = start_indices[i]
            end = start + L

            win_vals = s_valid.iloc[start:end].copy()
            win_vals = win_vals.ffill().bfill()

            out = pd.Series(index=df.index, dtype=float)
            out.loc[win_vals.index] = win_vals.to_numpy()
            out.name = f"{col}{sep}{i}"

            blocks.append(out.to_frame())

    if not blocks:
        return pd.DataFrame(index=df.index)

    df_result = pd.concat(blocks, axis=1)

    #print("DEBUG 11", len(df.columns), len(df_result.columns))

    return df_result

# def split_windows(
#     df: pd.DataFrame,
#     n: int,
#     fc_horizon: int,
#     pct: float = 0.80,
#     sep: str = "_",
#     trim_edge_nans: bool = True,
# ) -> pd.DataFrame:
#     """
#     Split a time series DataFrame into n overlapping windows.

#     If trim_edge_nans=True, leading and trailing rows where *all* columns are NaN
#     are removed before windowing. This makes it safe to call the function again
#     on a DataFrame that already contains edge-NaNs from previous processing.
#     """

#     if n <= 0:
#         raise ValueError("`n` must be >= 1.")
#     if fc_horizon < 0:
#         raise ValueError("`fc_horizon` must be >= 0.")

#     df_work = df

#     if trim_edge_nans:
#         mask = df_work.notna().any(axis=1)
#         if not mask.any():
#             return pd.DataFrame()

#         first_idx = mask.idxmax()
#         last_idx = mask[::-1].idxmax()

#         df_work = df_work.loc[first_idx:last_idx]

#     T = int(len(df_work))
#     if T == 0:
#         return pd.DataFrame()

#     H = int(fc_horizon)
#     if T <= H:
#         return pd.DataFrame()

#     L_target = H + int(round(pct * T))
#     L = max(H + 1, min(T, L_target))

#     max_n = max(1, T - L + 1)
#     n_eff = min(int(n), max_n)

#     blocks = []
#     for i in range(n_eff):
#         start = i
#         end = start + L
#         win = df_work.iloc[start:end].copy()

#         win = win.ffill().bfill()
#         win = win.loc[:, ~win.isna().all(axis=0)]

#         win = win.add_suffix(f"{sep}{i}")
#         blocks.append(win)

#     if not blocks:
#         return pd.DataFrame()

#     return pd.concat(blocks, axis=1)


# def split_df_train_val_test(
#     df: pd.DataFrame,
#     n: int = 5,
#     fc_horizon: int = 26,
#     freq: int = 52,
#     n_freq: float = 2.75, # 2.5,
# ):
#     """
#     Build rolling-like train/val/test windows from a single time series such that:
#       - windows may overlap within train/val/test,
#       - but the final `fc_horizon` points (target horizon) of Train/Val/Test do NOT overlap in time.

#     Window length is fixed via frequency:
#         L = round(freq * n_freq)

#     NEW (requested): Only the TRAIN windows are adjusted to use the full available history:
#       - the OLDEST train window starts at index 0,
#       - the NEWEST train window stays unchanged (same end index as before),
#       - intermediate train windows are evenly spaced by their start indices between these two.
#     Validation and Test windows remain unchanged.

#     Parameters
#     ----------
#     df : pd.DataFrame
#         Input time series as a dataframe.
#     n : int
#         Number of rolling windows per split (train/val/test).
#     fc_horizon : int
#         Forecast horizon; last `fc_horizon` points of each window are the target horizon.
#     freq : int
#         Base frequency (e.g., 52 for weekly seasonality).
#     n_freq : float
#         Number of frequencies included in each window. Window length is round(freq * n_freq).

#     Returns
#     -------
#     df_train, df_val, df_test : pd.DataFrame
#         Concatenated windows for train/val/test; each window is suffixed by `_split{i}`.
#         Note: split numbering follows the internal end-index ordering (split1 = newest).
#     """
#     T = len(df)
#     if T == 0:
#         raise ValueError("Empty dataframe.")
#     if n <= 0:
#         raise ValueError("n must be positive.")
#     if fc_horizon <= 0:
#         raise ValueError("fc_horizon must be positive.")
#     if freq <= 0:
#         raise ValueError("freq must be positive.")
#     if n_freq <= 0:
#         raise ValueError("n_freq must be positive.")

#     # Fixed window length from frequency specification
#     ts_length = int(round(freq * n_freq))
#     if ts_length <= 0:
#         raise ValueError("Computed window length must be at least 1.")
#     if ts_length > T:
#         raise ValueError(f"Computed window length {ts_length} exceeds series length T={T}.")

#     # Remaining room after one window plus two safety gaps (train->val, val->test),
#     # each safety gap is exactly fc_horizon to prevent overlap of target horizons across splits.
#     remaining = T - ts_length - 2 * fc_horizon
#     if remaining <= 0:
#         raise ValueError("Time series too short: need T > window_length + 2*fc_horizon.")

#     # Choose the largest feasible inner step such that we can place n windows in each split.
#     if n == 1:
#         step = 1
#     else:
#         step = remaining // (3 * (n - 1))
#         if step < 1:
#             raise ValueError("Time series too short to place the requested number of windows.")
#         step = int(step)

#     # Build end indices (exclusive) for test windows (newest -> oldest)
#     test_ends = [T - i * step for i in range(n)]
#     earliest_test_end = test_ends[-1]

#     # Validation ends at least fc_horizon earlier than the earliest test end
#     val_first_end = earliest_test_end - fc_horizon
#     val_ends = [val_first_end - i * step for i in range(n)]
#     earliest_val_end = val_ends[-1]

#     # Train ends at least fc_horizon earlier than the earliest validation end
#     train_first_end = earliest_val_end - fc_horizon
#     train_ends = [train_first_end - i * step for i in range(n)]  # newest -> oldest

#     # ---- NEW: adjust ONLY the training windows to use full history ----
#     def adjust_train_ends_to_use_full_history(train_ends_list, L, n_windows):
#         """
#         Adjust ONLY training windows so that:
#           - oldest train window starts at 0,
#           - newest train window stays unchanged,
#           - intermediate starts are evenly spaced between them.

#         Input/Output end indices are 0-based and exclusive, ordered newest -> oldest.
#         """
#         if n_windows <= 1:
#             return train_ends_list

#         newest_end = train_ends_list[0]
#         newest_start = newest_end - L
#         if newest_start <= 0:
#             # Newest window already starts at 0 (or cannot be shifted earlier).
#             return train_ends_list

#         # Evenly space start indices from 0 (oldest) to newest_start (newest).
#         starts_oldest_to_newest = [
#             int(round((newest_start) * i / (n_windows - 1))) for i in range(n_windows)
#         ]
#         starts_oldest_to_newest[0] = 0
#         starts_oldest_to_newest[-1] = newest_start

#         # Ensure monotonicity after rounding (overlaps are allowed).
#         for i in range(1, n_windows):
#             if starts_oldest_to_newest[i] < starts_oldest_to_newest[i - 1]:
#                 starts_oldest_to_newest[i] = starts_oldest_to_newest[i - 1]

#         ends_oldest_to_newest = [s + L for s in starts_oldest_to_newest]
#         return list(reversed(ends_oldest_to_newest))  # newest -> oldest

#     train_ends = adjust_train_ends_to_use_full_history(train_ends, ts_length, n)

#     def make_window(end_idx: int, length: int) -> pd.DataFrame:
#         start_idx = end_idx - length
#         if start_idx < 0:
#             raise ValueError("Computed window start is negative. Time series too short.")
#         win = df.iloc[start_idx:end_idx].copy()
#         return win.ffill().bfill()

#     df_train = pd.DataFrame()
#     df_val = pd.DataFrame()
#     df_test = pd.DataFrame()

#     for i, e in enumerate(train_ends, start=1):
#         win = make_window(e, ts_length).add_suffix(f"_split{i}")
#         df_train = pd.concat([df_train, win], axis=1)

#     for i, e in enumerate(val_ends, start=1):
#         win = make_window(e, ts_length).add_suffix(f"_split{i}")
#         df_val = pd.concat([df_val, win], axis=1)

#     for i, e in enumerate(test_ends, start=1):
#         win = make_window(e, ts_length).add_suffix(f"_split{i}")
#         df_test = pd.concat([df_test, win], axis=1)

#     return df_train, df_val, df_test



def split_df_train_val_test(
    df: pd.DataFrame,
    n: int = 5,
    fc_horizon: int = 26,
    freq: int = 52,
    n_freq: float = 2.75,
):
    """
    Build rolling-like train/val/test windows from a single time series such that:
      - windows may overlap within train/val/test,
      - but the final `fc_horizon` points (target horizon) of Train/Val/Test do NOT overlap in time.

    Window length is fixed via frequency:
        L = round(freq * n_freq)

    Training windows are adjusted to use the full available history:
      - the OLDEST train window starts at index 0,
      - the NEWEST train window remains unchanged (same end index as before),
      - intermediate train windows are evenly spaced by their start indices between these two.
    Validation and Test windows are unchanged.

    IMPORTANT CHANGE (requested):
      - Split numbering is now chronological: `_split1` is the OLDEST window,
        `_split{n}` is the NEWEST window (for train/val/test respectively).

    Parameters
    ----------
    df : pd.DataFrame
        Input time series as a dataframe.
    n : int
        Number of rolling windows per split (train/val/test).
    fc_horizon : int
        Forecast horizon; last `fc_horizon` points of each window are the target horizon.
    freq : int
        Base frequency (e.g., 52 for weekly seasonality).
    n_freq : float
        Number of frequencies included in each window. Window length is round(freq * n_freq).

    Returns
    -------
    df_train, df_val, df_test : pd.DataFrame
        Concatenated windows for train/val/test; each window is suffixed by `_split{i}` where
        i increases with recency (split1 = oldest, split{n} = newest).
    """
    T = len(df)
    if T == 0:
        raise ValueError("Empty dataframe.")
    if n <= 0:
        raise ValueError("n must be positive.")
    if fc_horizon <= 0:
        raise ValueError("fc_horizon must be positive.")
    if freq <= 0:
        raise ValueError("freq must be positive.")
    if n_freq <= 0:
        raise ValueError("n_freq must be positive.")

    # Fixed window length from frequency specification
    ts_length = int(round(freq * n_freq))
    if ts_length <= 0:
        raise ValueError("Computed window length must be at least 1.")
    if ts_length > T:
        raise ValueError(f"Computed window length {ts_length} exceeds series length T={T}.")

    # Remaining room after one window plus two safety gaps (train->val, val->test),
    # each safety gap is exactly fc_horizon to prevent overlap of target horizons across splits.
    remaining = T - ts_length - 2 * fc_horizon
    if remaining <= 0:
        raise ValueError("Time series too short: need T > window_length + 2*fc_horizon.")

    # Choose the largest feasible inner step such that we can place n windows in each split.
    if n == 1:
        step = 1
    else:
        step = remaining // (3 * (n - 1))
        if step < 1:
            raise ValueError("Time series too short to place the requested number of windows.")
        step = int(step)

    # Build end indices (exclusive) for test windows (newest -> oldest)
    test_ends = [T - i * step for i in range(n)]
    earliest_test_end = test_ends[-1]  # oldest test window end

    # Validation ends at least fc_horizon earlier than the earliest test end
    val_first_end = earliest_test_end - fc_horizon
    val_ends = [val_first_end - i * step for i in range(n)]
    earliest_val_end = val_ends[-1]  # oldest val window end

    # Train ends at least fc_horizon earlier than the earliest validation end
    train_first_end = earliest_val_end - fc_horizon
    train_ends = [train_first_end - i * step for i in range(n)]  # newest -> oldest

    # ---- Adjust ONLY the training windows to use full history ----
    def adjust_train_ends_to_use_full_history(train_ends_list, L, n_windows):
        """
        Adjust ONLY training windows so that:
          - the oldest train window starts at 0,
          - the newest train window stays unchanged,
          - intermediate starts are evenly spaced between them.

        Input/Output end indices are 0-based and exclusive, ordered newest -> oldest.
        """
        if n_windows <= 1:
            return train_ends_list

        newest_end = train_ends_list[0]
        newest_start = newest_end - L
        if newest_start <= 0:
            # Newest window already starts at 0 (or cannot be shifted earlier).
            return train_ends_list

        # Evenly space start indices from 0 (oldest) to newest_start (newest).
        starts_oldest_to_newest = [
            int(round(newest_start * i / (n_windows - 1))) for i in range(n_windows)
        ]
        starts_oldest_to_newest[0] = 0
        starts_oldest_to_newest[-1] = newest_start

        # Ensure monotonicity after rounding (overlaps are allowed).
        for i in range(1, n_windows):
            if starts_oldest_to_newest[i] < starts_oldest_to_newest[i - 1]:
                starts_oldest_to_newest[i] = starts_oldest_to_newest[i - 1]

        ends_oldest_to_newest = [s + L for s in starts_oldest_to_newest]
        return list(reversed(ends_oldest_to_newest))  # back to newest -> oldest

    train_ends = adjust_train_ends_to_use_full_history(train_ends, ts_length, n)

    def make_window(end_idx: int, length: int) -> pd.DataFrame:
        start_idx = end_idx - length
        if start_idx < 0:
            raise ValueError("Computed window start is negative. Time series too short.")
        win = df.iloc[start_idx:end_idx].copy()
        return win.ffill().bfill()

    def concat_windows_chronological(ends_newest_to_oldest, length: int) -> pd.DataFrame:
        """
        Create windows and suffix them so that:
          - split1 = oldest
          - split{n} = newest
        """
        out_df = pd.DataFrame()
        ends_oldest_to_newest = list(reversed(ends_newest_to_oldest))
        for i, e in enumerate(ends_oldest_to_newest, start=1):
            win = make_window(e, length).add_suffix(f"_split{i}")
            out_df = pd.concat([out_df, win], axis=1)
        return out_df

    df_train = concat_windows_chronological(train_ends, ts_length)
    df_val   = concat_windows_chronological(val_ends, ts_length)
    df_test  = concat_windows_chronological(test_ends, ts_length)

    return df_train, df_val, df_test
