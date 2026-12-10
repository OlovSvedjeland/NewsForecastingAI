
import pandas as pd
import pyarrow as pa
import pyarrow.csv as csv
import pyarrow.parquet as pq

from datetime import datetime, timedelta
from urllib.error import HTTPError, URLError
from urllib.request import urlopen
from pathlib import Path
from zipfile import ZipFile
from io import BytesIO

import json
import time

def download_file(url, columns, retries=3):

    for attempt in range(retries):
        try:
            with urlopen(url, timeout=30) as response:
                content = response.read()
            break

        except (URLError, TimeoutError) as e:

            if isinstance(e, HTTPError) and e.code == 404:
                raise

            if attempt == retries - 1:
                raise

            time.sleep(2 ** attempt)

    # Convert ZIP -> Arrow Table
    with ZipFile(BytesIO(content)) as archive:
        with archive.open(archive.namelist()[0]) as file:

            return csv.read_csv(
                file,
                read_options=csv.ReadOptions(
                    column_names=columns
                ),
                parse_options=csv.ParseOptions(
                    delimiter="\t"
                ),
                convert_options=csv.ConvertOptions(
                    column_types={
                        col: pa.string()
                        for col in columns
                    },
                    strings_can_be_null=True
                )
            )


def download_gdelt(start_date, days):

    start = datetime.fromisoformat(start_date)
    root = Path(f"data_{start:%Y-%m-%d}_{days}days")

    base_url = "https://data.gdeltproject.org/gdeltv2"

    events_columns = pd.read_csv(
        "../GDELT_2.0_Events_Column_Labels_Header_Row_Sep2016.csv"
    )["tableId"].tolist()

    mentions_columns = pd.read_csv(
        "../GDELT_2.0_eventMentions_Column_Labels_Header_Row_Sep2016(1).tsv",
        sep="\t",
        index_col=0
    )["0"].tolist()

    datasets = {
        "export": (events_columns, "EventsCombined"),
        "mentions": (mentions_columns, "MentionsCombined")
    }

    log_dir = root / "logs"
    log_dir.mkdir(parents=True, exist_ok=True)

    for day in range(days):

        date = start + timedelta(days=day)
        date_string = date.strftime("%Y-%m-%d")

        print(f"\nDay {day + 1}/{days}: {date_string}")

        for dataset, (columns, folder) in datasets.items():

            destination = root / folder
            destination.mkdir(parents=True, exist_ok=True)

            output_file = destination / f"{date_string}.parquet"
            log_file = log_dir / f"{date_string}_{dataset}.json"

            # Reuse existing downloads
            if output_file.exists() and log_file.exists():
                print(f"Skipping {dataset}: already saved")
                continue

            temp_file = output_file.with_suffix(".tmp")

            schema = pa.schema([
                (col, pa.string()) for col in columns
            ])

            failed = []
            rows = 0

            with pq.ParquetWriter(
                temp_file,
                schema,
                compression="zstd"
            ) as writer:

                for i in range(96):

                    timestamp = date + timedelta(minutes=15 * i)

                    url = (
                        f"{base_url}/"
                        f"{timestamp:%Y%m%d%H%M%S}.{dataset}.CSV.zip"
                    )

                    try:
                        table = download_file(url, columns)

                    except Exception as e:

                        failed.append({
                            "timestamp": str(timestamp),
                            "url": url,
                            "error": str(e)
                        })

                        print(f"Failed: {timestamp} - {e}")
                        continue

                    writer.write_table(table)
                    rows += table.num_rows

                    del table

                    if (i + 1) % 24 == 0:
                        print(f"{dataset}: {i + 1}/96 files")

            if rows > 0:
                temp_file.replace(output_file)
            else:
                temp_file.unlink(missing_ok=True)

                if output_file.exists():
                    raise RuntimeError(
                        f"No new data for {output_file}"
                    )

            temp_log = log_file.with_suffix(".tmp")
            temp_log.write_text(json.dumps(failed, indent=2))
            temp_log.replace(log_file)

            print(f"Saved {dataset}: {rows:,} rows")
            print(f"Failed downloads: {len(failed)}")

    print("\nDownload complete!")

    return root
