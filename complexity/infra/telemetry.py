"""Offline pandas analysis of sampled GPU metrics, not a live DCGM collector."""


def summarize_gpu_samples(frame):
    """Aggregate per-node/device samples with explicit metric units.

    Columns: timestamp, node, gpu_id, utilization_pct, memory_used_mib,
    memory_total_mib, power_w. Means are sample-weighted, not time integrals.
    """
    import pandas as pd

    columns = [
        "timestamp",
        "node",
        "gpu_id",
        "utilization_pct",
        "memory_used_mib",
        "memory_total_mib",
        "power_w",
    ]
    missing = set(columns) - set(frame.columns)
    if missing:
        raise ValueError(f"missing telemetry columns: {sorted(missing)}")
    data = frame[columns].copy()
    if data.isna().any().any():
        raise ValueError("telemetry must not contain null values")
    data["timestamp"] = pd.to_datetime(data["timestamp"], utc=True, errors="raise")
    if data["timestamp"].isna().any():
        raise ValueError("invalid telemetry timestamps")
    for key in ("node", "gpu_id"):
        data[key] = data[key].astype("string")
        if data[key].str.strip().eq("").any():
            raise ValueError(f"{key} must not be empty")
    for col in columns[3:]:
        data[col] = pd.to_numeric(data[col], errors="raise")
        if (
            data[col].isna().any()
            or data[col].lt(0).any()
            or data[col].isin([float("inf"), -float("inf")]).any()
        ):
            raise ValueError(f"invalid non-finite or negative {col}")
    if (
        data.utilization_pct.gt(100).any()
        or data.memory_total_mib.le(0).any()
        or data.memory_used_mib.gt(data.memory_total_mib).any()
    ):
        raise ValueError("utilization or memory metrics are outside valid bounds")
    if data.duplicated(["timestamp", "node", "gpu_id"]).any():
        raise ValueError("duplicate GPU sample timestamps")
    data["memory_used_pct"] = 100 * data.memory_used_mib / data.memory_total_mib
    return (
        data.groupby(["node", "gpu_id"], observed=True)
        .agg(
            samples=("timestamp", "size"),
            first_sample=("timestamp", "min"),
            last_sample=("timestamp", "max"),
            mean_utilization_pct=("utilization_pct", "mean"),
            peak_memory_used_pct=("memory_used_pct", "max"),
            mean_power_w=("power_w", "mean"),
        )
        .reset_index()
    )
