
import pandas as pd

from pathlib import Path
from urllib.parse import urlparse


# ==================================================
# DATA SCHEMAS
# ==================================================

EVENT_SCHEMA = {
    "datetime": {
        "DATEADDED": "%Y%m%d%H%M%S",
        "SQLDATE": "%Y%m%d"
    },

    "integer": [
        "Year",
        "IsRootEvent",
        "NumMentions",
        "NumSources",
        "NumArticles"
    ],

    "float": [
        "FractionDate",
        "GoldsteinScale",
        "AvgTone",

        "Actor1Geo_Lat",
        "Actor1Geo_Long",

        "Actor2Geo_Lat",
        "Actor2Geo_Long",

        "ActionGeo_Lat",
        "ActionGeo_Long"
    ]
}


MENTION_SCHEMA = {
    "datetime": {
        "EventTimeDate": "%Y%m%d%H%M%S",
        "MentionTimeDate": "%Y%m%d%H%M%S"
    },

    "integer": [
        "SentenceID",
        "Actor1CharOffset",
        "Actor2CharOffset",
        "ActionCharOffset",
        "InRawText",
        "Confidence",
        "MentionDocLen"
    ],

    "float": [
        "MentionDocTone"
    ]
}


# ==================================================
# DATA CONVERSION
# ==================================================

def get_domain(url):
    try:
        return urlparse(str(url)).hostname or "UNKNOWN"
    except ValueError:
        return "UNKNOWN"


def apply_schema(df, schema):

    # Standardize column names and default data type
    df = df.rename(columns={
        "GlobalEventID": "GLOBALEVENTID"
    }).astype("string")

    # Datetime columns
    for col, date_format in schema["datetime"].items():

        df[col] = pd.to_datetime(
            df[col],
            format=date_format,
            utc=True,
            errors="coerce"
        )

    # Integer columns
    for col in schema["integer"]:

        df[col] = pd.to_numeric(
            df[col],
            errors="coerce"
        ).astype("Int64")

    # Floating-point columns
    for col in schema["float"]:

        df[col] = pd.to_numeric(
            df[col],
            errors="coerce"
        ).astype("float64")

    return df


def prepare_events(df):

    df = apply_schema(df, EVENT_SCHEMA)

    df["source_domain"] = (
        df["SOURCEURL"]
        .map(get_domain)
        .astype("string")
    )

    return df.sort_values([
        "GLOBALEVENTID",
        "DATEADDED"
    ])


def prepare_mentions(df):

    df = apply_schema(df, MENTION_SCHEMA)

    return df.sort_values([
        "GLOBALEVENTID",
        "MentionTimeDate"
    ])


# ==================================================
# FILE PROCESSING
# ==================================================

def preprocess(root, force=False):

    root = Path(root)
    output = root / "processed"

    datasets = {
        "EventsCombined": prepare_events,
        "MentionsCombined": prepare_mentions
    }

    for dataset, prepare in datasets.items():

        input_dir = root / dataset
        output_dir = output / dataset

        output_dir.mkdir(parents=True, exist_ok=True)

        files = sorted(input_dir.glob("*.parquet"))

        if not files:
            raise FileNotFoundError(input_dir)

        print(f"\nProcessing {dataset}")
        print(f"Found {len(files)} days")

        processed_count = 0
        skipped_count = 0

        for i, file in enumerate(files):

            destination = output_dir / file.name

            # Reuse previously processed files
            if (
                not force
                and destination.exists()
                and destination.stat().st_mtime
                >= file.stat().st_mtime
            ):
                skipped_count += 1
                continue

            # Read and process one day
            df = prepare(pd.read_parquet(file))

            # Write atomically
            temp_file = destination.with_suffix(".tmp")

            df.to_parquet(
                temp_file,
                compression="zstd",
                index=False
            )

            temp_file.replace(destination)

            processed_count += 1

            print(
                f"{i + 1}/{len(files)} | "
                f"{file.stem} | "
                f"{len(df):,} rows"
            )

            del df

        print(f"Processed: {processed_count}")
        print(f"Skipped: {skipped_count}")

    print("\nPreprocessing complete!")

    return output
