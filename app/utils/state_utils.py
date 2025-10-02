import streamlit as st
import pandas as pd

def ensure_state():
    ss = st.session_state
    #### general 
    if "data" not in ss:
        ss["data"] = None                   # full data
    if "freq" not in ss:
        ss["freq"] = None
    if "notes" not in ss:
        ss["notes"] = ""
    if "theme" not in ss:
        ss["theme"] = "dark"
    #### Page Forecast
    if "active_col" not in ss:
        ss["active_col"] = None
    if "selected_cols" not in ss:
        ss["selected_cols"] = []
    if "models" not in ss:
        ss["models"] = {}                   # dict: model_key -> fitted model object
    if "forecasts" not in ss:
        ss["forecasts"] = {}                # optional cache of forecasts
    if "model_name" not in ss:
        ss["model_name"] = {}
    if "model_params" not in ss:
        ss["model_params"] = {}
    if "fc_horizon" not in ss:
        ss["fc_horizon"] = 12               # default global holdout size
    if "predictions" not in ss:
        ss["predictions"] = {}
    # if "test_windows_n" not in ss:
    #     ss["test_windows_n"] = 5        # default number of rolling windows
    # if "test_windows_W" not in ss:
    #     ss["test_windows_W"] = int(2 * ss["fc_horizon"])  # default length W
    # if "test_windows" not in ss:
    #     ss["test_windows"] = []           # list of windows (dicts)t size
    if "last_horizon" not in ss:
        ss["last_horizon"] = 12
    if "oos_forecasts" not in ss:
        ss["oos_forecasts"] = {}   # dict: model_key -> DataFrame (index aligned to test set)
    #### Page study
    if "study_results" not in ss:
        ss["study_results"] = None             # training split if


# TODO Dies muss in den Kern
# def apply_test_split():
#     ss = st.session_state
#     df = ss.get("data", None)
#     h = int(ss.get("fc_horizon", 12))
#     test_mode_flag = ss.get("test_mode", False)
#     if df is None or not isinstance(df, pd.DataFrame) or len(df) == 0 or not test_mode_flag:
#         # Test Mode OFF or no data: use full data
#         ss["data_train"] = df.copy() if isinstance(df, pd.DataFrame) else df
#         ss["data_test"] = df.iloc[0:0].copy() if isinstance(df, pd.DataFrame) else None  # position-based indexing into DataFrame
#         ss["test_windows"] = []
#         return

#     # --- Test Mode ON: build rolling windows inside a held-out block of length W ---
#     n = int(ss.get("test_windows_n", 5))
#     W = int(ss.get("test_windows_W", 2 * h))
#     if W < h:
#         W = h  # ensure at least one window is possible

#     N = len(df)
#     # If dataset too small for W, fall back to classic split of size h
#     if N <= max(W, h) + 4:
#         ss["data_train"] = df.iloc[:-h].copy()  # position-based indexing into DataFrame
#         ss["data_test"]  = df.iloc[-h:].copy()  # position-based indexing into DataFrame
#         # define a single window aligned to the last h points
#         o = max(0, N - h - h)  # origin before the last h
#         test_index = df.index[-h:]
#         ss["test_windows"] = [{"origin_iloc": int(o), "test_index": test_index}]
#         return

#     holdout_start_iloc = max(0, N - W)
#     origin_min = holdout_start_iloc
#     origin_max = N - h  # inclusive

#     # Guard: if even this is impossible, shrink W
#     if origin_max < origin_min:
#         holdout_start_iloc = max(0, N - h)
#         origin_min = holdout_start_iloc
#         origin_max = N - h

#     # Evenly space n origins between origin_min and origin_max
#     origins = [origin_max]
#     if n > 1 and origin_max > origin_min:
#         import numpy as _np
#         origins = _np.linspace(origin_min, origin_max, num=int(n), dtype=int).tolist()
#     origins = sorted(list(dict.fromkeys(int(o) for o in origins if origin_min <= int(o) <= origin_max)))

#     # Store train/test preview and windows
#     ss["data_train"] = df.iloc[:holdout_start_iloc].copy()  # position-based indexing into DataFrame
#     ss["data_test"]  = df.iloc[holdout_start_iloc:].copy()  # position-based indexing into DataFrame
#     windows = []
#     for o in origins:
#         test_slice = df.index[o:o+int(h)]
#         if len(test_slice) == int(h):
#             windows.append({"origin_iloc": int(o), "test_index": test_slice})
#     ss["test_windows"] = windows
#     return

#     if h <= 0 or len(df) <= h:
#         ss["data_train"] = df.copy()
#         ss["data_test"] = df.iloc[0:0].copy()  # position-based indexing into DataFrame
#         return
#     ss["data_train"] = df.iloc[:-h].copy()  # position-based indexing into DataFrame
#     ss["data_test"]  = df.iloc[-h:].copy()  # position-based indexing into DataFrame

def get_current_dataframe():
    ss = st.session_state
    if ss.get("test_mode", False) and isinstance(ss.get("data_train", None), pd.DataFrame):
        return ss["data_train"]
    return ss.get("data", None)

def get_test_dataframe():
    return st.session_state.get("data_test", None)
