# utils/persist_utils.py
from __future__ import annotations
from typing import Any, Dict, List
import numpy as np
import pandas as pd

# --- packing ---

def _pack(obj: Any) -> Any:
    """Convert study_results into JSON/Pickle friendly shapes."""
    if obj is None or isinstance(obj, (str, int, float, bool)):
        return obj
    if isinstance(obj, np.generic):
        return obj.item()
    if isinstance(obj, (list, tuple)):
        return {"_t": "tuple", "v": [_pack(x) for x in obj]} if isinstance(obj, tuple) else [_pack(x) for x in obj]
    if isinstance(obj, set):
        return {"_t": "set", "v": [_pack(x) for x in obj]}
    if isinstance(obj, dict):
        return {str(k): _pack(v) for k, v in obj.items()}
    if isinstance(obj, pd.DataFrame):
        return {"_t": "df", "v": obj.to_dict(orient="split")}
    if isinstance(obj, pd.Series):
        return {"_t": "series", "v": {"index": obj.index.tolist(), "values": obj.tolist(), "name": obj.name}}
    if isinstance(obj, np.ndarray):
        return {"_t": "nd", "v": obj.tolist()}
    # fallback: try to stringify
    try:
        return str(obj)
    except Exception:
        return None

def pack_study_results(out: Dict[str, Any]) -> Dict[str, Any]:
    """Pack full study_results into a JSON-serializable dict."""
    return _pack(out)

# --- unpacking ---

def _unpack(obj: Any) -> Any:
    """Reconstruct original types from packed representation."""
    if isinstance(obj, dict) and "_t" in obj:
        t = obj["_t"]
        v = obj.get("v")
        if t == "df":
            return pd.DataFrame(**v)
        if t == "series":
            return pd.Series(v["values"], index=v["index"], name=v.get("name"))
        if t == "nd":
            return np.array(v)
        if t == "set":
            return set(_unpack(x) for x in v)
        if t == "tuple":
            return tuple(_unpack(x) for x in v)
    if isinstance(obj, list):
        return [_unpack(x) for x in obj]
    if isinstance(obj, dict):
        return {k: _unpack(v) for k, v in obj.items()}
    return obj

def unpack_study_results(packed: Dict[str, Any]) -> Dict[str, Any]:
    """Unpack JSON-serialized study_results back to original Python types."""
    return _unpack(packed)
