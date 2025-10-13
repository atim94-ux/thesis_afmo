import numpy as np
import pandas as pd

import pandas as pd

def split_windows(
    df: pd.DataFrame,
    n: int,
    fc_horizon: int,
    pct: float = 0.80,
    sep: str = "__win_",
) -> pd.DataFrame:
    """
    Build overlapping windows with stride=1 so that the effective window length
    (L - H) is approximately pct * T, where T is the series length and H is the
    forecast horizon. Window length is set to:
        L = clip(H + round(pct * T), min=H+1, max=T)

    The number of possible windows with stride=1 is max_n = T - L + 1.
    The parameter `n` acts as an upper bound; the function builds min(n, max_n) windows.
    Returns a DataFrame of shape (L, n_eff * df.shape[1]) or empty if infeasible.
    """
    if n <= 0:
        raise ValueError("`n` must be >= 1.")
    if fc_horizon < 0:
        raise ValueError("`fc_horizon` must be >= 0.")

    T = int(len(df))
    if T == 0:
        return pd.DataFrame()

    H = int(fc_horizon)
    if T <= H:
        # Not enough rows to include at least H+1 observations
        return pd.DataFrame()

    # Target effective length: (L - H) ≈ pct * T
    L_target = H + int(round(pct * T))
    # Enforce valid bounds for L
    L = max(H + 1, min(T, L_target))

    # Number of stride-1 windows that fit
    max_n = max(1, T - L + 1)
    n_eff = min(int(n), max_n)

    blocks = []
    for i in range(n_eff):
        start = i
        end = start + L  # last window ends exactly at T
        win = df.iloc[start:end].reset_index(drop=True).copy()

        # Fill missing values and drop columns that are entirely NaN
        win = win.ffill().bfill()
        win = win.loc[:, ~win.isna().all(axis=0)]

        # Tag columns by window id
        win = win.add_suffix(f"{sep}{i}")
        blocks.append(win)

    if not blocks:
        return pd.DataFrame()

    return pd.concat(blocks, axis=1)


def split_df_train_val_test(
    df: pd.DataFrame,
    n: int = 5,
    fc_horizon: int = 12,
    step_unit: int = 52,   # 'freq'
    base_blocks: int = 4,  # initial ts_length = base_blocks * step_unit
):
    """
    Build rolling train/val/test matrices with n windows each.
    All three outputs have exactly ts_length rows and no NaNs.

    Rules:
      - ts_length starts at base_blocks * step_unit and is reduced by step_unit
        until T - ts_length >= n * 3 (space for test/val/train roll starts).
      - Roll distance n_roll_steps = floor((T - ts_length) / (3*n)); at least 1.
      - Each window is the last ts_length rows of a truncated prefix; indices are reset.
    """
    T = int(len(df))
    if T == 0:
        raise ValueError("Empty dataframe.")

    ts_length = base_blocks * step_unit
    while (T - ts_length) < n * 3 and ts_length - step_unit > 0:
        ts_length -= step_unit
    if ts_length <= 0 or ts_length > T:
        raise ValueError("Time series too short for requested configuration.")

    n_roll_steps = int(np.floor((T - ts_length) / (3 * n)))
    n_roll_steps = max(1, n_roll_steps)  # ensure progress

    def last_window(df_sub, L):
        """Return exactly L rows from the end, index reset, NaNs filled."""
        win = df_sub.iloc[-L:].reset_index(drop=True).copy()
        return win.ffill().bfill()

    df_train, df_val, df_test = pd.DataFrame(), pd.DataFrame(), pd.DataFrame()

    for i in range(n):
        cut_test = T - (n_roll_steps * i)
        cut_val  = T - (n_roll_steps * i + n_roll_steps * n)
        cut_tr   = T - (n_roll_steps * i + n_roll_steps * n * 2)

        if cut_test >= ts_length:
            df_test  = pd.concat([df_test,  last_window(df.iloc[:cut_test], ts_length)], axis=1, ignore_index=True)
        if cut_val  >= ts_length:
            df_val   = pd.concat([df_val,   last_window(df.iloc[:cut_val],  ts_length)], axis=1, ignore_index=True)
        if cut_tr   >= ts_length:
            df_train = pd.concat([df_train, last_window(df.iloc[:cut_tr],   ts_length)], axis=1, ignore_index=True)

    # # Drop columns with too few non-zero entries
    # def drop_sparse_cols(dfx):
    #     keep = (dfx != 0).sum(axis=0) >= min_nonzero
    #     return dfx.loc[:, keep]

    # df_train = drop_sparse_cols(df_train)
    # df_val   = drop_sparse_cols(df_val)
    # df_test  = drop_sparse_cols(df_test)

    # Ensure all three have consistent row counts and contain no NaNs
    assert len(df_train) == len(df_val) == len(df_test) == ts_length, "Row lengths mismatch."
    assert not df_train.isna().any().any() and not df_val.isna().any().any() and not df_test.isna().any().any(), "NaNs present."

    return df_train, df_val, df_test


