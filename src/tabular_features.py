"""Build cached, point-in-time tabular datasets for NewsOrNo / TabICL."""

from pathlib import Path
import hashlib
import json
from numbers import Integral

import numpy as np
import pandas as pd


SPLITS = ("train", "validation", "test")
POSITIONS = ("first", "middle", "latest")
MENTION_NUMERICAL = ("MentionDocTone", "Confidence", "MentionDocLen")
MENTION_CATEGORICAL = ("MentionSourceName",)
KEYS = ["GLOBALEVENTID", "timestamp", "target", "split"]
NS_PER_MINUTE = 60 * 1_000_000_000


def _quote(name):
    return '"' + name.replace('"', '""') + '"'


def _timestamps_ns(series):
    dates = pd.to_datetime(series, utc=True, errors="raise")
    if dates.isna().any():
        raise ValueError(f"Missing timestamp in {series.name}")
    return dates.to_numpy(dtype="datetime64[ns]").astype(np.int64)


def _clean_categories(series):
    # Keep the original value, except for empty/whitespace-only strings.
    values = series.astype("string")
    return values.mask(values.str.strip().eq("")).astype(object).where(
        values.notna() & values.str.strip().ne(""), np.nan
    )


def _clean_numbers(series):
    return pd.to_numeric(series, errors="coerce").replace(
        [np.inf, -np.inf], np.nan
    ).astype("float64")


def _feature_names(event_numerical, event_categorical, lags):
    numerical = list(event_numerical) + ["event_age_minutes"]
    numerical += [f"sources_lag_{lag}m" for lag in lags]
    numerical += [f"mentions_lag_{lag}m" for lag in lags]
    numerical += [
        f"{position}_{feature}"
        for position in POSITIONS
        for feature in (*MENTION_NUMERICAL, "age_minutes")
    ]
    categorical = list(event_categorical) + [
        f"{position}_{feature}"
        for position in POSITIONS
        for feature in MENTION_CATEGORICAL
    ]
    features = numerical + categorical
    if len(set(features)) != len(features) or set(features) & set(KEYS):
        raise ValueError("Duplicate or reserved feature names")
    return numerical, categorical


def _sample_index(con, sample_counts, seed):
    """Fixed hash-ranked samples; no zero undersampling or target weighting."""
    parts = []
    for split in SPLITS:
        n = sample_counts.get(split, 0)
        if not n:
            continue
        print(f"Sampling {split}: {n:,} snapshots", flush=True)
        frame = con.sql(f"""
            SELECT GLOBALEVENTID, timestamp, target
            FROM {split}_data
            ORDER BY hash(GLOBALEVENTID, timestamp, {seed}),
                     GLOBALEVENTID, timestamp
            LIMIT {n}
        """).df()
        if len(frame) != n:
            raise ValueError(f"{split}: requested {n:,}, found {len(frame):,}")
        frame["split"] = split
        parts.append(frame)
    samples = pd.concat(parts, ignore_index=True)
    if samples[KEYS].isna().any().any():
        raise ValueError("Missing ID, timestamp, target or split in index")
    if samples.duplicated(["GLOBALEVENTID", "timestamp"]).any():
        raise ValueError("Duplicate snapshots in experiment index")
    if (samples["target"] < 0).any():
        raise ValueError("Negative target in experiment index")
    return samples


def _read_metadata(con, samples, events_path, mentions_path, event_columns):
    """Scan each extracted parquet once; keep only sampled event IDs."""
    cutoffs = (samples.groupby("GLOBALEVENTID", sort=False, as_index=False)
               ["timestamp"].max().rename(columns={"timestamp": "last_prediction"}))
    con.register("tabular_cutoffs", cutoffs)
    event_select = ", ".join(f'e.{_quote(c)}' for c in event_columns)
    # Stable tie-breaker using source URL, then all selected metadata.
    event_order = ", ".join(["e.DATEADDED", "e.SOURCEURL"] +
                            [f'e.{_quote(c)}' for c in event_columns])
    print("Reading selected event metadata...", flush=True)
    events = con.execute(f"""
        SELECT e.GLOBALEVENTID, e.DATEADDED, {event_select}
        FROM read_parquet(?) e
        JOIN tabular_cutoffs s USING (GLOBALEVENTID)
        WHERE e.DATEADDED < s.last_prediction
        QUALIFY ROW_NUMBER() OVER (
            PARTITION BY e.GLOBALEVENTID ORDER BY {event_order}
        ) = 1
    """, [str(events_path)]).df()

    mention_select = ", ".join(f'm.{_quote(c)}' for c in
                              (*MENTION_NUMERICAL, *MENTION_CATEGORICAL))
    print("Reading selected mention histories...", flush=True)
    mentions = con.execute(f"""
        SELECT m.GLOBALEVENTID, m.MentionTimeDate,
               m.MentionIdentifier, {mention_select}
        FROM read_parquet(?) m
        JOIN tabular_cutoffs s USING (GLOBALEVENTID)
        WHERE m.MentionTimeDate < s.last_prediction
    """, [str(mentions_path)]).df()
    con.unregister("tabular_cutoffs")
    return events, mentions


def _construct_features(samples, events, mentions, event_numerical,
                        event_categorical, lags):
    """Every history lookup uses strict < cutoff, including lag zero."""
    numerical, categorical = _feature_names(event_numerical, event_categorical, lags)
    result = samples[KEYS].merge(events, on="GLOBALEVENTID", how="left",
                                 sort=False, validate="many_to_one")
    if result["DATEADDED"].isna().any():
        raise ValueError("Sampled event missing from extracted Events.parquet")
    prediction_ns = _timestamps_ns(result["timestamp"])
    registered_ns = _timestamps_ns(result.pop("DATEADDED"))
    if np.any(registered_ns >= prediction_ns):
        raise ValueError("Event metadata not available before prediction")
    result["event_age_minutes"] = (prediction_ns - registered_ns) / NS_PER_MINUTE

    # Multiple mentions may have the same timestamp. Break ties deterministically.
    # Exact ties across these fields produce identical selected feature values.
    mentions = mentions.sort_values([
        "GLOBALEVENTID", "MentionTimeDate", "MentionIdentifier",
        *MENTION_CATEGORICAL, *MENTION_NUMERICAL
    ], kind="stable", na_position="last").reset_index(drop=True)
    mention_ns = _timestamps_ns(mentions["MentionTimeDate"])
    source_names = mentions["MentionSourceName"].to_numpy(dtype=object)
    mention_values = {
        c: _clean_numbers(mentions[c]).to_numpy() for c in MENTION_NUMERICAL
    }
    mention_values.update({
        c: _clean_categories(mentions[c]).to_numpy() for c in MENTION_CATEGORICAL
    })

    n = len(result)
    lag_ns = np.asarray(lags, dtype=np.int64) * NS_PER_MINUTE
    source_counts = np.zeros((n, len(lags)), dtype=np.int64)
    mention_counts = np.zeros_like(source_counts)
    selected = np.full((n, len(POSITIONS)), -1, dtype=np.int64)
    mention_groups = mentions.groupby("GLOBALEVENTID", sort=False).indices

    print("Constructing point-in-time features...", flush=True)
    for event_id, rows in result.groupby("GLOBALEVENTID", sort=False).indices.items():
        history = mention_groups.get(event_id)
        if history is None or not len(history):
            raise ValueError(f"No mention history for sampled event {event_id}")
        times = mention_ns[history]
        cutoff = prediction_ns[rows, None] - lag_ns[None, :]
        mention_counts[rows] = np.searchsorted(times, cutoff, side="left")

        # First appearance of each distinct valid source, in chronological order.
        # Preserve the source name exactly as in the original target definition.
        raw_sources = pd.Series(source_names[history], dtype="string")
        valid = (raw_sources.notna() & raw_sources.str.strip().ne("")).to_numpy(dtype=bool)
        first = (~raw_sources.duplicated()).to_numpy(dtype=bool) & valid
        first_times = times[first]
        source_counts[rows] = np.searchsorted(first_times, cutoff, side="left")

        observed = np.searchsorted(times, prediction_ns[rows], side="left")
        if np.any(observed == 0):
            raise ValueError(f"No strictly earlier mentions for event {event_id}")
        selected[rows, 0] = history[0]
        selected[rows, 1] = history[observed // 2]
        selected[rows, 2] = history[observed - 1]

    if np.any(selected < 0):
        raise ValueError("Unresolved mention selection")
    if (np.any(np.diff(source_counts, axis=1) > 0) or
            np.any(np.diff(mention_counts, axis=1) > 0) or
            np.any(source_counts > mention_counts)):
        raise ValueError("Invalid cumulative history")

    for i, lag in enumerate(lags):
        result[f"sources_lag_{lag}m"] = source_counts[:, i]
        result[f"mentions_lag_{lag}m"] = mention_counts[:, i]
    for i, position in enumerate(POSITIONS):
        chosen = selected[:, i]
        ages = (prediction_ns - mention_ns[chosen]) / NS_PER_MINUTE
        if np.any(ages <= 0):
            raise ValueError("Mention at or after prediction time")
        result[f"{position}_age_minutes"] = ages
        for feature, values in mention_values.items():
            result[f"{position}_{feature}"] = values[chosen]

    for feature in event_numerical:
        result[feature] = _clean_numbers(result[feature])
    for feature in event_categorical:
        result[feature] = _clean_categories(result[feature])

    if len(result) != len(samples):
        raise ValueError("Snapshot count changed during feature construction")
    return result[KEYS + numerical + categorical]


def _file_signature(path):
    stat = path.stat()
    return {"path": str(path.resolve()), "size": stat.st_size,
            "mtime_ns": stat.st_mtime_ns}


def build_tabular_dataset(*, root, event_numerical, event_categorical,
                          history_lags_minutes, sample_counts, seed=42,
                          force=False):
    """Return a cached Parquet path. Active feature selection is external."""
    import duckdb

    root = Path(root).resolve()
    event_numerical = list(event_numerical)
    event_categorical = list(event_categorical)
    lags = list(history_lags_minutes)
    if (not lags or lags[0] != 0 or
            any(not isinstance(lag, Integral) or lag < 0 for lag in lags) or
            lags != sorted(set(lags))):
        raise ValueError("Lags must be unique ascending non-negative integers starting at 0")
    lags = [int(lag) for lag in lags]
    if (set(sample_counts) - set(SPLITS) or
            any(not isinstance(n, Integral) or n < 0 for n in sample_counts.values()) or
            not any(sample_counts.values())):
        raise ValueError("Invalid sample counts")
    sample_counts = {split: int(sample_counts.get(split, 0)) for split in SPLITS}
    if not isinstance(seed, Integral) or not 0 <= seed < 2**63:
        raise ValueError("Seed must be a non-negative 64-bit integer")
    seed = int(seed)
    numerical, categorical = _feature_names(event_numerical, event_categorical, lags)
    events_path = root / "experiment" / "Events.parquet"
    mentions_path = root / "experiment" / "Mentions.parquet"
    database_path = root / "Experiment.duckdb"
    index_path = root / "TrainingIndex.parquet"
    inputs = [events_path, mentions_path, database_path, index_path]
    wal = database_path.with_suffix(".duckdb.wal")
    if wal.exists():
        inputs.append(wal)
    manifest = {
        "implementation_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "duckdb_version": duckdb.__version__,
        "inputs": [_file_signature(path) for path in inputs],
        "event_numerical": event_numerical,
        "event_categorical": event_categorical,
        "history_lags_minutes": lags,
        "sample_counts": sample_counts,
        "seed": seed,
    }
    fingerprint = hashlib.sha256(json.dumps(manifest, sort_keys=True).encode()).hexdigest()[:16]
    output_dir = root / "experiment" / "tabular"
    output_dir.mkdir(parents=True, exist_ok=True)
    path = output_dir / f"TabularDataset_{fingerprint}.parquet"
    metadata_path = path.with_suffix(".json")
    if path.exists() and metadata_path.exists() and not force:
        import pyarrow.parquet as pq
        meta = pq.ParquetFile(path).metadata
        if (json.loads(metadata_path.read_text(encoding="utf-8")) == manifest and
                meta.num_rows == sum(sample_counts.values()) and
                pq.read_schema(path).names == KEYS + numerical + categorical):
            print(f"Reusing cached dataset: {path.name}", flush=True)
            return path

    with duckdb.connect(str(database_path), read_only=True) as con:
        con.execute("SET memory_limit = '2GB'")
        con.execute("SET threads = 2")
        con.execute("SET TimeZone = 'UTC'")
        samples = _sample_index(con, sample_counts, seed)
        events, mentions = _read_metadata(con, samples, events_path, mentions_path,
                                          event_numerical + event_categorical)
    dataset = _construct_features(samples, events, mentions, event_numerical,
                                  event_categorical, lags)
    if [_file_signature(p) for p in inputs] != manifest["inputs"]:
        raise RuntimeError("Input files changed during construction; rerun")
    temporary = path.with_suffix(".tmp.parquet")
    metadata_tmp = metadata_path.with_suffix(".tmp.json")
    try:
        dataset.to_parquet(temporary, engine="pyarrow", compression="zstd", index=False)
        metadata_tmp.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
        temporary.replace(path)
        metadata_tmp.replace(metadata_path)
    finally:
        temporary.unlink(missing_ok=True)
        metadata_tmp.unlink(missing_ok=True)
    print(f"Saved {len(dataset):,} snapshots, {len(numerical)+len(categorical)} features", flush=True)
    return path
