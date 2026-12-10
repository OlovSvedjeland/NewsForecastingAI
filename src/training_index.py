
import duckdb
import pandas as pd
import json

from pathlib import Path
from datetime import date, timedelta
from math import ceil


def connect(database=":memory:"):
    con = duckdb.connect(str(database))

    con.execute("SET memory_limit = '2GB'")
    con.execute("SET threads = 2")
    con.execute("SET TimeZone = 'UTC'")

    return con


def save_parquet(relation, path):
    temp = path.with_suffix(".tmp")

    relation.write_parquet(
        str(temp),
        compression="zstd"
    )

    temp.replace(path)


# ==================================================
# EVENT & SOURCE INDEX
# ==================================================

def build_source_index(root, force=False):

    root = Path(root)
    processed = root / "processed"
    output = root / "source_index"

    output.mkdir(exist_ok=True)

    events_path = output / "EventStarts.parquet"
    sources_path = output / "FirstSources.parquet"

    event_files = sorted(
        (processed / "EventsCombined").glob("*.parquet")
    )

    mention_files = sorted(
        (processed / "MentionsCombined").glob("*.parquet")
    )

    if not event_files or not mention_files:
        raise FileNotFoundError("Processed data missing")

    latest_input = max(
        file.stat().st_mtime
        for file in event_files + mention_files
    )

    if (
        not force
        and events_path.exists()
        and sources_path.exists()
        and events_path.stat().st_mtime >= latest_input
        and sources_path.stat().st_mtime >= latest_input
    ):
        print("Source index already exists")
        return output

    with connect() as con:

        con.read_parquet(
            [str(f) for f in event_files]
        ).create_view("raw_events")

        con.read_parquet(
            [str(f) for f in mention_files]
        ).create_view("raw_mentions")

        print("Finding first mentions per source...")

        first_sources = con.sql("""
            SELECT
                GLOBALEVENTID,
                MentionSourceName,
                MIN(MentionTimeDate) AS first_seen
            FROM raw_mentions
            WHERE GLOBALEVENTID IS NOT NULL
                AND MentionTimeDate IS NOT NULL
                AND MentionSourceName IS NOT NULL
                AND TRIM(MentionSourceName) <> ''
            GROUP BY
                GLOBALEVENTID,
                MentionSourceName
        """)

        save_parquet(first_sources, sources_path)

        con.read_parquet(
            str(sources_path)
        ).create_view("first_sources")

        print("Finding event start times...")

        event_starts = con.sql("""
            WITH event_times AS (
                SELECT
                    GLOBALEVENTID,
                    MIN(DATEADDED) AS registered
                FROM raw_events
                WHERE GLOBALEVENTID IS NOT NULL
                GROUP BY GLOBALEVENTID
            ),

            first_mentions AS (
                SELECT
                    GLOBALEVENTID,
                    MIN(first_seen) AS first_mention
                FROM first_sources
                GROUP BY GLOBALEVENTID
            )

            SELECT
                GLOBALEVENTID,
                registered,
                first_mention
            FROM event_times
            INNER JOIN first_mentions
                USING (GLOBALEVENTID)
        """)

        save_parquet(event_starts, events_path)

    print("Source index complete!")

    return output


# ==================================================
# TRAINING INDEX
# ==================================================

def build_training_index(
    root,
    start_date,
    days,
    prediction_interval_hours=1,
    forecast_horizon_hours=6,
    monitoring_hours=72
):

    root = Path(root)
    source_index = root / "source_index"

    if min(
        prediction_interval_hours,
        forecast_horizon_hours,
        monitoring_hours
    ) <= 0:
        raise ValueError("Time parameters must be positive")

    data_start = date.fromisoformat(start_date)
    data_end = data_start + timedelta(days=days)

    n_snapshots = ceil(
        monitoring_hours / prediction_interval_hours
    )

    # Read failed download timestamps
    failed_times = []

    for file in (root / "logs").glob("*.json"):

        errors = json.loads(file.read_text())

        for error in errors:
            failed_times.append(error["timestamp"])

    gaps_df = pd.DataFrame({
        "gap_time": pd.to_datetime(
            failed_times,
            utc=True
        )
    }).drop_duplicates()

    with connect() as con:

        con.register("data_gaps", gaps_df)

        con.read_parquet(
            str(source_index / "EventStarts.parquet")
        ).create_view("event_starts")

        con.read_parquet(
            str(source_index / "FirstSources.parquet")
        ).create_view("first_sources")

        print("Generating prediction timestamps...")

        con.execute(f"""
            CREATE TEMP TABLE snapshots AS

            WITH candidates AS (
                SELECT
                    GLOBALEVENTID,
                    registered,
                    first_mention,

                    GREATEST(
                        registered,
                        first_mention
                    )
                    + INTERVAL '15 minutes'
                    + i * INTERVAL '{prediction_interval_hours} hours'
                    AS prediction_time

                FROM event_starts

                CROSS JOIN range(0, {n_snapshots}) AS r(i)

                WHERE registered >=
                    TIMESTAMPTZ '{data_start} 00:00:00+00'
            )

            SELECT *
            FROM candidates c

            WHERE prediction_time
                + INTERVAL '{forecast_horizon_hours} hours'
                <= TIMESTAMPTZ '{data_end} 00:00:00+00'

            AND NOT EXISTS (
                SELECT 1
                FROM data_gaps g

                WHERE g.gap_time >= LEAST(
                    c.registered,
                    c.first_mention
                )

                AND g.gap_time <
                    c.prediction_time
                    + INTERVAL '{forecast_horizon_hours} hours'
            )
        """)

        print("Calculating targets...")

        training_index = con.sql(f"""
            SELECT
                s.GLOBALEVENTID,
                s.prediction_time AS timestamp,
                COUNT(f.first_seen)::INTEGER AS target

            FROM snapshots s

            LEFT JOIN first_sources f
                ON s.GLOBALEVENTID = f.GLOBALEVENTID

                AND f.first_seen >= s.prediction_time

                AND f.first_seen <
                    s.prediction_time
                    + INTERVAL '{forecast_horizon_hours} hours'

            GROUP BY
                s.GLOBALEVENTID,
                s.prediction_time
        """)

        index_path = root / "TrainingIndex.parquet"

        save_parquet(training_index, index_path)

    print("Training index complete!")

    return index_path
