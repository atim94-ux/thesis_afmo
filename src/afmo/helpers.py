import numpy as np
import pandas as pd
import re

def make_df_fc_zero(s, X):
    ni = (pd.RangeIndex(s.index[-1]+1, s.index[-1]+1+X) if not isinstance(s.index,pd.DatetimeIndex) else pd.date_range(s.index[-1]+(s.index.freq or pd.tseries.frequencies.to_offset(pd.infer_freq(s.index) or "D")), periods=X, freq=(s.index.freq or pd.infer_freq(s.index) or "D")))
    idx = s.index.append(ni); df = pd.DataFrame(index=idx, columns=["mean","lower","upper","is"], dtype=float)
    df.loc[s.index,["mean","lower","upper"]]=np.nan; df.loc[idx.difference(s.index),["mean","lower","upper"]]=0.0
    df.loc[s.index,"is"]=0.0; df.loc[idx.difference(s.index),"is"]=np.nan; return df

def make_df_fc_meanfill(s, X):
    ni=(pd.RangeIndex(s.index[-1]+1,s.index[-1]+1+X) if not isinstance(s.index,pd.DatetimeIndex) else pd.date_range(s.index[-1]+(s.index.freq or pd.tseries.frequencies.to_offset(pd.infer_freq(s.index) or "D")), periods=X, freq=(s.index.freq or pd.infer_freq(s.index) or "D")))
    idx=s.index.append(ni); df=pd.DataFrame(index=idx, columns=["mean","lower","upper","is"], dtype=float); df.loc[s.index,["mean","lower","upper"]]=np.nan; df.loc[idx.difference(s.index),["mean","lower","upper"]]=0.0; df.loc[s.index,"is"]=0.0; df.loc[idx.difference(s.index),"is"]=np.nan
    m=float(s.mean()); c=["mean","lower","upper","is"]; df[c]=df[c].where(df[c].isna(), m)
    return df

def find_nearest_series_euclidean(
    X: pd.DataFrame,
    dict_features_y: dict | pd.Series,
    k: int = 5,
) -> pd.DataFrame:
    """
    k-NN using standardized Euclidean distance.
    - Non-numeric -> NaN
    - ±Inf -> NaN
    - Drop all-NaN columns
    - Impute remaining NaNs with column means
    - Z-score with X mean/std (ddof=0); std==0/NaN -> 1.0
    Returns a DataFrame with a single column 'distance', sorted ascending.
    """
    # Make k robust (handle floats, negatives)
    k_eff = int(k) if isinstance(k, (int, float, np.integer, np.floating)) else 5
    k_eff = max(0, k_eff)

    # Coerce to numeric; treat ±inf as missing
    Xf = X.apply(pd.to_numeric, errors="coerce").replace([np.inf, -np.inf], np.nan)

    # Remove columns with no information
    Xf = Xf.loc[:, ~Xf.isna().all(axis=0)]
    if Xf.shape[1] == 0 or Xf.shape[0] == 0:
        return pd.DataFrame(columns=["distance"], index=X.index)

    # Impute missing values with column means
    col_means = Xf.mean(axis=0)
    Xf = Xf.fillna(col_means)

    # Align y's features to Xf's columns; impute missing with the same means
    y = pd.Series(dict_features_y, dtype=float).reindex(Xf.columns)
    y = y.replace([np.inf, -np.inf], np.nan).fillna(col_means)

    # Z-score using X statistics; protect against zero/NaN std
    mu = Xf.mean(axis=0)
    sigma = Xf.std(axis=0, ddof=0).replace(0.0, 1.0).fillna(1.0)
    Xz = (Xf - mu) / sigma
    yz = (y - mu) / sigma

    # Final safety: replace any remaining non-finite values
    Xz = Xz.replace([np.inf, -np.inf], 0.0).fillna(0.0)
    yz = yz.replace([np.inf, -np.inf], 0.0).fillna(0.0)

    # Euclidean distance (sqrt can be omitted if only ranking matters)
    diff = Xz.values - yz.values
    if diff.shape[0] == 0:
        return pd.DataFrame(columns=["distance"], index=X.index)
    dist = np.sqrt(np.einsum("ij,ij->i", diff, diff))

    # Return the top-k nearest rows
    out = pd.DataFrame({"distance": dist}, index=X.index).sort_values("distance")
    return out.head(min(k_eff, len(out)))

def freq_to_periods_per_year(freq, *, days=365.0, bdays=260.0) -> int:
    """
    Map pandas frequency strings to integer periods per year.
    Accepts ints (returned as-is) or strings like 'W-MON','2W','M','QS','A','H','T','S','min'.
    """
    if isinstance(freq, int) and not isinstance(freq, bool):
        return max(1, freq)

    f = str(freq).strip().upper()
    f = {"MIN": "T", "MINUTE": "T", "MINUTES": "T", "HOUR": "H", "HOURS": "H"}.get(f, f)

    off = pd.tseries.frequencies.to_offset(f)
    n = getattr(off, "n", 1) or 1
    name = getattr(off, "name", f).upper()
    base = name.split("-")[0]  # e.g. 'W-MON' -> 'W'

    table = {
        "W": 52.0, "D": days, "B": bdays,
        "H": 24.0 * days, "T": 60.0 * 24.0 * days, "S": 60.0 * 60.0 * 24.0 * days,
        "M": 12.0, "MS": 12.0, "BM": 12.0, "BMS": 12.0, "CBM": 12.0, "CBMS": 12.0,
        "Q": 4.0, "QS": 4.0, "BQ": 4.0, "BQS": 4.0,
        "A": 1.0, "AS": 1.0, "Y": 1.0, "YS": 1.0, "BA": 1.0, "BAS": 1.0, "BY": 1.0, "BYS": 1.0,
    }

    per_year = table.get(base) or table.get(re.sub(r"^\d+", "", base))
    if per_year is None:
        raise ValueError(f"Unsupported frequency '{freq}'")

    return max(1, int(round(per_year / float(n))))



