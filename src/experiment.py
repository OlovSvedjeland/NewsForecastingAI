
from pathlib import Path
from datetime import date
from math import isfinite

from src.training_index import connect, save_parquet


def sample_experiment(
    root,
    fraction,
    train_end,
    validation_end,
    forecast_horizon_hours
):

    root = Path(root)

    train_end = date.fromisoformat(train_end)
    validation_end = date.fromisoformat(validation_end)

    if not 0 < fraction <= 1:
        raise ValueError("Invalid fraction")

    if train_end >= validation_end:
        raise ValueError("Invalid split dates")

    if (
        not isfinite(forecast_horizon_hours)
        or forecast_horizon_hours <= 0
    ):
        raise ValueError("Invalid forecast horizon")

    sample_per_mille = round(fraction * 1000)

    if sample_per_mille == 0:
        raise ValueError("Fraction too small")

    index_path = root / "TrainingIndex.parquet"
    database_path = root / "Experiment.duckdb"

    if not index_path.exists():
        raise FileNotFoundError(index_path)

    source = index_path.resolve().as_posix()
    source = source.replace("'", "''")

    with connect(database_path) as con:

        con.execute(f"""
            CREATE OR REPLACE VIEW experiment_index AS

            WITH assigned AS (
                SELECT *,

                    CASE
                        WHEN timestamp
                            + INTERVAL '{forecast_horizon_hours} hours'
                            <= TIMESTAMPTZ '{train_end} 00:00:00+00'
                        THEN 'train'

                        WHEN timestamp >=
                            TIMESTAMPTZ '{train_end} 00:00:00+00'

                            AND timestamp
                                + INTERVAL '{forecast_horizon_hours} hours'
                                <= TIMESTAMPTZ '{validation_end} 00:00:00+00'
                        THEN 'validation'

                        WHEN timestamp >=
                            TIMESTAMPTZ '{validation_end} 00:00:00+00'
                        THEN 'test'

                        ELSE NULL

                    END AS split

                FROM read_parquet('{source}')

                WHERE hash(GLOBALEVENTID) % 1000
                    < {sample_per_mille}
            )

            SELECT *
            FROM assigned
            WHERE split IS NOT NULL
        """)

        # Create separate logical views
        for split in ["train", "validation", "test"]:

            con.execute(f"""
                CREATE OR REPLACE VIEW {split}_data AS

                SELECT *
                FROM experiment_index
                WHERE split = '{split}'
            """)

        summary = con.sql("""
            SELECT
                split,
                COUNT(*) AS samples,
                COUNT(*) FILTER (
                    WHERE target = 0
                ) AS zeros,
                COUNT(*) FILTER (
                    WHERE target > 0
                ) AS positives,
                AVG(target) AS mean_target

            FROM experiment_index
            GROUP BY split
            ORDER BY MIN(timestamp)
        """).df()

    return summary


def sample_train_epoch(
    root,
    zero_keep_fraction,
    epoch,
    seed=42
):

    root = Path(root)

    if not 0 < zero_keep_fraction <= 1:
        raise ValueError("Invalid zero_keep_fraction")

    buckets = 1_000_000
    threshold = round(zero_keep_fraction * buckets)

    if threshold == 0:
        raise ValueError("Fraction too small")

    probability = threshold / buckets

    epoch = int(epoch)
    seed = int(seed)

    with connect(root / "Experiment.duckdb") as con:

        sampled = con.sql(f"""
            SELECT *,

                CASE
                    WHEN target = 0
                    THEN {1.0 / probability}
                    ELSE 1.0
                END AS sample_weight

            FROM train_data

            WHERE target > 0

                OR (
                    target = 0

                    AND hash(
                        GLOBALEVENTID,
                        timestamp,
                        {seed},
                        {epoch}
                    ) % {buckets} < {threshold}
                )
        """)

        output = root / "TrainEpoch.parquet"

        save_parquet(sampled, output)

    return output

def extract_experiment(root):

    root = Path(root)
    processed = root / "processed"
    output = root / "experiment"

    output.mkdir(exist_ok=True)

    with connect(root / "Experiment.duckdb") as con:

        con.execute("SET preserve_insertion_order = false")

        # Identify selected events and their latest prediction
        con.execute("""
            CREATE TEMP TABLE selected_events AS

            SELECT
                GLOBALEVENTID,
                MAX(timestamp) AS last_prediction

            FROM experiment_index

            GROUP BY GLOBALEVENTID
        """)

        datasets = [
            ("EventsCombined", "Events", "DATEADDED"),
            ("MentionsCombined", "Mentions", "MentionTimeDate")
        ]

        for folder, name, time_column in datasets:

            print(f"Extracting {name}...", flush=True)

            con.read_parquet(
                str(processed / folder / "*.parquet")
            ).create_view("raw_data", replace=True)

            extracted = con.sql(f"""
                SELECT d.*

                FROM raw_data d

                INNER JOIN selected_events s
                    USING (GLOBALEVENTID)

                WHERE d.{time_column} < s.last_prediction
            """)

            path = output / f"{name}.parquet"

            save_parquet(extracted, path)

            print(
                f"Saved {name}: "
                f"{path.stat().st_size / 1e6:.2f} MB"
            )

    print("Extraction complete!")

    return output