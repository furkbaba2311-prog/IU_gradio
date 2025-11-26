import os

import numpy as np
import pandas as pd

"""
The best single approach to feed time-series data to an LLM is:

🏆 Statistical + Trend Summary (window-level features)

Why this is the best:

- Most stable
- Zero hallucination
- Works with small datasets (like your 200 rows)
- Captures the real behavior (mean, std, spikes, drift, trend)
- LLMs understand summarized patterns far better than raw rows or embeddings
- Lowest false positives
- Works for ANY time series (x,y,z sensors)

What you give the LLM:

A compact summary per window, for example:

Axis1: mean=0.52, std=0.04, min=0.47, max=0.61, trend=slightly upward
Axis2: mean=0.70, std=0.03, min=0.65, max=0.76, trend=flat
Axis3: mean=0.41, std=0.02, min=0.38, max=0.45, trend=slightly downward
Spikes: Axis2 at row 34, Axis3 at row 15
Missing values: none
Change-points: detected at rows 20, 44

The LLM can then give:

- Fault likelihood
- Suspicious axes
- Risk score
- Explanation

✔ Best accuracy
✔ Best reasoning
✔ Best reliability
✔ Best signal understanding

Final Answer:
👉 Use “Statistical + Trend Summary” as the single best approach.
"""


# -----------------------------------------------------------------------------
# 1) Chunking function – split DataFrame into chunks of 50 rows
# -----------------------------------------------------------------------------
def chunk_dataframe(df: pd.DataFrame, chunk_size: int = 50) -> list[pd.DataFrame]:
    """
    Split a DataFrame into chunks of at most `chunk_size` rows.

    Returns a list of smaller DataFrames, preserving columns and index.
    """
    chunks: list[pd.DataFrame] = []
    n = len(df)
    for start in range(0, n, chunk_size):
        end = start + chunk_size
        chunks.append(df.iloc[start:end])
    return chunks


def _axis_trend(values: pd.Series) -> str:
    """Very simple trend estimate: compare mean of first vs second half."""
    arr = values.to_numpy(dtype=float)
    n = len(arr)
    if n < 4:
        return "insufficient data"
    mid = n // 2
    first_mean = np.nanmean(arr[:mid])
    second_mean = np.nanmean(arr[mid:])
    diff = second_mean - first_mean
    rel = diff / (abs(first_mean) + 1e-8)
    if rel > 0.1:
        return "upward"
    if rel < -0.1:
        return "downward"
    return "flat"


def _axis_spike_counts(values: pd.Series) -> tuple[int, int]:
    """Return (#points > mean+2*std, #points > mean+3*std), ignoring NaNs."""
    arr = values.to_numpy(dtype=float)
    mu = np.nanmean(arr)
    sigma = np.nanstd(arr)
    if sigma == 0 or np.isnan(sigma):
        return 0, 0
    z2 = mu + 2 * sigma
    z3 = mu + 3 * sigma
    count_2 = int(np.sum(arr > z2))
    count_3 = int(np.sum(arr > z3))
    return count_2, count_3


def build_statistical_prompt(df: pd.DataFrame, sensor_cols=None) -> str:
    """
    Build a concise text prompt containing statistical + trend info
    (mean, std, min, max, trend, spike counts, missing) for selected columns.

    This string is what you would send to an LLM as context.
    """
    if sensor_cols is None:
        # Default: all numeric columns
        sensor_cols = df.select_dtypes("number").columns.tolist()

    desc = df[sensor_cols].describe().T  # transpose for easier reading

    lines: list[str] = ["Statistical + trend summary of sensor data (window-level):"]

    total_rows = len(df)
    # Column-wise stats
    for col in sensor_cols:
        stats = desc.loc[col]
        col_series = df[col]
        missing = int(col_series.isna().sum())
        miss_pct = 100.0 * missing / max(total_rows, 1)
        trend = _axis_trend(col_series)
        spikes_2, spikes_3 = _axis_spike_counts(col_series)

        lines.append(
            f"- {col}: mean={stats['mean']:.4f}, std={stats['std']:.4f}, "
            f"min={stats['min']:.4f}, max={stats['max']:.4f}, "
            f"trend={trend}, "
            f"spikes_>2std={spikes_2}, spikes_>3std={spikes_3}, "
            f"missing={missing} ({miss_pct:.1f}% of window)"
        )

    # Global missing info
    total_missing = int(df[sensor_cols].isna().sum().sum())
    total_cells = total_rows * max(len(sensor_cols), 1)
    total_missing_pct = 100.0 * total_missing / max(total_cells, 1)

    lines.append(
        f"Overall missing values across all numeric columns: "
        f"{total_missing} cells ({total_missing_pct:.1f}% of all values in this window)."
    )

    return "\n".join(lines)


def detect_candidate_fault_rows(
    df: pd.DataFrame,
    sensor_cols=None,
    z_thresh: float = 3.0,
) -> list[dict]:
    """
    Simple rule-based fault candidates: values whose absolute z-score > z_thresh.

    Returns a list of dicts with keys:
      - row_index
      - time (if a 'time' column exists, else None)
      - axis
      - value
      - z_score
    """
    if sensor_cols is None:
        sensor_cols = df.select_dtypes("number").columns.tolist()

    time_col = "time" if "time" in df.columns else None

    candidates: list[dict] = []
    for col in sensor_cols:
        series = df[col].astype(float)
        arr = series.to_numpy(dtype=float)
        mu = np.nanmean(arr)
        sigma = np.nanstd(arr)
        if sigma == 0 or np.isnan(sigma):
            continue
        z_scores = (arr - mu) / sigma
        mask = np.abs(z_scores) > z_thresh
        idxs = np.where(mask)[0]
        for i in idxs:
            row_idx = df.index[i]
            candidates.append(
                {
                    "row_index": int(row_idx),
                    "time": df.iloc[i][time_col] if time_col else None,
                    "axis": col,
                    "value": float(arr[i]),
                    "z_score": float(z_scores[i]),
                }
            )

    return candidates


def summarize_fault_candidates(
    df: pd.DataFrame,
    sensor_cols=None,
    z_thresh: float = 3.0,
    max_points: int = 20,
) -> str:
    """
    Build a short human-readable summary of candidate fault rows using the
    simple z-score rule (|z| > z_thresh).
    """
    cands = detect_candidate_fault_rows(df, sensor_cols=sensor_cols, z_thresh=z_thresh)
    if not cands:
        return "No candidate fault rows found using |z| > " + str(z_thresh)

    if len(cands) > max_points:
        cands = cands[:max_points]

    lines: list[str] = [
        f"Candidate fault rows using |z| > {z_thresh} (showing up to {max_points}):"
    ]
    for c in cands:
        time_str = f", time={c['time']}" if c["time"] is not None else ""
        lines.append(
            f"- row_index={c['row_index']}{time_str}, axis={c['axis']}, "
            f"value={c['value']:.4f}, z≈{c['z_score']:.2f}"
        )

    return "\n".join(lines)


if __name__ == "__main__":
    # Optional local demo: load a CSV if available and show stats.
    script_dir = os.path.dirname(os.path.abspath(__file__))
    default_csv = os.path.join(script_dir, "Sample sensor data.csv")

    if os.path.exists(default_csv):
        df = pd.read_csv(default_csv)
        print(f"Loaded CSV file: {default_csv}")
        print(f"Shape: {df.shape}")
        print(f"Columns: {list(df.columns)}")
        print("\nFirst few rows:")
        print(df.head())

        # Example: chunk into 50-row pieces
        chunks = chunk_dataframe(df, chunk_size=50)
        print(f"\nNumber of chunks (size 50): {len(chunks)}")

        # Example: build statistical prompt for the whole dataset
        stat_prompt = build_statistical_prompt(df)
        print("\nSample statistical prompt to send to an LLM:\n")
        print(stat_prompt[:500], "...")  # print first 500 chars

        # Note: we now focus on the statistical + trend summary approach
        # as the primary way to feed time-series data to an LLM.
    else:
        print("No default CSV found; ways.py functions are still usable with any DataFrame.")
