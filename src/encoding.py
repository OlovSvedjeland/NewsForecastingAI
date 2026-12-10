
import json
import math
from pathlib import Path

from training_index import connect, save_parquet


def quote(name):
    return '"' + name.replace('"', '""') + '"'


def encode_table(
    con,
    source,
    destination,
    metadata,
    time_column,
    numerical,
    categorical
):

    columns = metadata + numerical + categorical

    if len(columns) != len(set(columns)):
        raise ValueError("Duplicate feature columns")

    con.read_parquet(
        str(source)
    ).create_view("raw_data", replace=True)

    expressions = [quote(col) for col in metadata]

    # Convert numerical features
    for col in numerical:

        value = f"TRY_CAST({quote(col)} AS DOUBLE)"

        expressions.append(f"""
            CASE WHEN isfinite({value})
                THEN {value}
                ELSE NULL
            END AS {quote(col)}
        """)

    # Convert categorical features
    for col in categorical:

        expressions.append(f"""
            NULLIF(
                CAST({quote(col)} AS VARCHAR), ''
            ) AS {quote(col)}
        """)

    con.execute(f"""
        CREATE OR REPLACE TEMP VIEW clean_data AS
        SELECT {", ".join(expressions)}
        FROM raw_data
    """)

    # Only use training information to fit the encoder
    con.execute(f"""
        CREATE OR REPLACE TEMP TABLE fit_data AS

        SELECT d.*
        FROM clean_data d

        INNER JOIN train_cutoffs t
            USING (GLOBALEVENTID)

        WHERE d.{quote(time_column)} < t.cutoff
    """)

    statistics = {}
    vocabularies = {}

    output_columns = [
        f"d.{quote(col)}" for col in metadata
    ]

    joins = []

    # Estimate numerical parameters
    for col in numerical:

        mean, std = con.execute(f"""
            SELECT
                AVG({quote(col)}),
                STDDEV_POP({quote(col)})
            FROM fit_data
        """).fetchone()

        if mean is None or not math.isfinite(mean):
            mean = 0.0

        if std is None or not math.isfinite(std) or std == 0:
            std = 1.0

        statistics[col] = {
            "mean": mean,
            "std": std
        }

        output_columns.append(f"""
            CAST(
                COALESCE(
                    (d.{quote(col)} - ({mean})) / {std},
                    0
                ) AS FLOAT
            ) AS {quote(col)}
        """)

        output_columns.append(f"""
            CAST(
                d.{quote(col)} IS NULL AS UTINYINT
            ) AS {quote(col + "_missing")}
        """)

    # Build categorical vocabularies
    for i, col in enumerate(categorical):

        table = f"vocab_{i}"

        con.execute(f"""
            CREATE OR REPLACE TEMP TABLE {table} AS

            SELECT
                category_value,

                CAST(
                    ROW_NUMBER() OVER (
                        ORDER BY category_value
                    ) + 2 AS INTEGER
                ) AS code

            FROM (
                SELECT DISTINCT
                    {quote(col)} AS category_value

                FROM fit_data
                WHERE {quote(col)} IS NOT NULL
            )
        """)

        vocabularies[col] = dict(
            con.execute(f"""
                SELECT category_value, code
                FROM {table}
            """).fetchall()
        )

        joins.append(f"""
            LEFT JOIN {table} v{i}
                ON d.{quote(col)} = v{i}.category_value
        """)

        output_columns.append(f"""
            CAST(
                CASE
                    WHEN d.{quote(col)} IS NULL THEN 2
                    ELSE COALESCE(v{i}.code, 1)
                END AS INTEGER
            ) AS {quote(col)}
        """)

    encoded = con.sql(f"""
        SELECT {", ".join(output_columns)}

        FROM clean_data d

        {" ".join(joins)}
    """)

    save_parquet(encoded, destination)

    con.execute("DROP TABLE fit_data")

    for i in range(len(categorical)):
        con.execute(f"DROP TABLE vocab_{i}")

    print(f"Saved {destination.name}")

    return vocabularies, statistics


def encode_features(
    root,
    event_numerical,
    event_categorical,
    mention_numerical,
    mention_categorical
):

    root = Path(root)
    experiment = root / "experiment"

    with connect(root / "Experiment.duckdb") as con:

        con.execute("SET preserve_insertion_order = false")

        print("Preparing training cutoffs...")

        con.execute("""
            CREATE TEMP TABLE train_cutoffs AS

            SELECT
                GLOBALEVENTID,
                MAX(timestamp) AS cutoff

            FROM train_data

            GROUP BY GLOBALEVENTID
        """)

        print("Encoding Events...")

        event_vocab, event_stats = encode_table(
            con,
            source=experiment / "Events.parquet",
            destination=experiment / "EncodedEvents.parquet",
            metadata=[
                "GLOBALEVENTID",
                "DATEADDED",
                "SQLDATE"
            ],
            time_column="DATEADDED",
            numerical=event_numerical,
            categorical=event_categorical
        )

        print("Encoding Mentions...")

        mention_vocab, mention_stats = encode_table(
            con,
            source=experiment / "Mentions.parquet",
            destination=experiment / "EncodedMentions.parquet",
            metadata=[
                "GLOBALEVENTID",
                "EventTimeDate",
                "MentionTimeDate"
            ],
            time_column="MentionTimeDate",
            numerical=mention_numerical,
            categorical=mention_categorical
        )

    encoder = {
        "event_numerical": event_numerical,
        "event_categorical": event_categorical,
        "mention_numerical": mention_numerical,
        "mention_categorical": mention_categorical,
        "event_vocab": event_vocab,
        "mention_vocab": mention_vocab,
        "event_stats": event_stats,
        "mention_stats": mention_stats
    }

    with open(
        experiment / "Encoder.json",
        "w",
        encoding="utf-8"
    ) as file:
        json.dump(encoder, file, indent=2, ensure_ascii=False)

    print("Feature encoding complete!")

    return encoder
