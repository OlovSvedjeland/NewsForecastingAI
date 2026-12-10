
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pyarrow.parquet as pq
import torch

from torch.utils.data import IterableDataset, DataLoader
from torch.nn.utils.rnn import pad_sequence

from training_index import connect, save_parquet
from encoding import quote


# ==================================================
# FEATURE STORE
# ==================================================

def numerical_columns(columns):

    return columns + [
        f"{col}_missing" for col in columns
    ]


def write_arrays(
    source,
    output,
    name,
    numerical,
    categorical
):

    file = pq.ParquetFile(source)
    n = file.metadata.num_rows

    groups = {
        "ids": (["event_id"], np.int64),
        "time": (["time_s"], np.int64),
        "num": (numerical, np.float32),
        "cat": (categorical, np.int32)
    }

    arrays = {}

    for key, (columns, dtype) in groups.items():

        shape = (
            (n,) if key in ["ids", "time"]
            else (n, len(columns))
        )

        arrays[key] = np.lib.format.open_memmap(
            output / f"{name}_{key}.npy",
            mode="w+",
            dtype=dtype,
            shape=shape
        )

    start = 0

    try:

        for batch in file.iter_batches(batch_size=250_000):

            end = start + batch.num_rows

            for key, (columns, dtype) in groups.items():

                values = [
                    batch.column(
                        batch.schema.get_field_index(col)
                    ).to_numpy(zero_copy_only=False)
                    for col in columns
                ]

                if key in ["ids", "time"]:

                    arrays[key][start:end] = values[0]

                elif columns:

                    arrays[key][start:end] = (
                        np.column_stack(values)
                    )

            start = end

        for array in arrays.values():
            array.flush()

    finally:

        file.close()

    print(f"Saved {name}: {n:,} rows", flush=True)


def prepare_feature_store(root):

    root = Path(root)
    experiment = root / "experiment"
    output = experiment / "feature_store"

    output.mkdir(exist_ok=True)

    with open(
        experiment / "Encoder.json",
        encoding="utf-8"
    ) as file:

        encoder = json.load(file)

    datasets = [
        ("event", "EncodedEvents.parquet", "DATEADDED"),
        ("mention", "EncodedMentions.parquet", "MentionTimeDate")
    ]

    for name, filename, time_column in datasets:

        print(f"Preparing {name} arrays...", flush=True)

        numerical = numerical_columns(
            encoder[f"{name}_numerical"]
        )

        categorical = encoder[f"{name}_categorical"]

        columns = ", ".join(
            quote(col)
            for col in numerical + categorical
        )

        feature_sql = f", {columns}" if columns else ""

        with TemporaryDirectory(dir=experiment) as temp:

            sorted_path = Path(temp) / "sorted.parquet"

            with connect() as con:

                con.read_parquet(
                    str(experiment / filename)
                ).create_view("encoded")

                sorted_data = con.sql(f"""
                    SELECT
                        CAST(GLOBALEVENTID AS BIGINT)
                            AS event_id,

                        CAST(epoch({quote(time_column)})
                            AS BIGINT) AS time_s

                        {feature_sql}

                    FROM encoded

                    ORDER BY event_id, time_s
                """)

                save_parquet(sorted_data, sorted_path)

            write_arrays(
                source=sorted_path,
                output=output,
                name=name,
                numerical=numerical,
                categorical=categorical
            )

    print("Building mention offsets...", flush=True)

    event_ids = np.load(
        output / "event_ids.npy",
        mmap_mode="r"
    )

    mention_ids = np.load(
        output / "mention_ids.npy",
        mmap_mode="r"
    )

    if np.any(event_ids[1:] <= event_ids[:-1]):
        raise ValueError("Event IDs are not unique and sorted")

    if np.any(mention_ids[1:] < mention_ids[:-1]):
        raise ValueError("Mention IDs are not sorted")

    # Verify event references
    for start in range(0, len(mention_ids), 250_000):

        ids = mention_ids[start:start + 250_000]

        positions = np.searchsorted(event_ids, ids)

        if (
            np.any(positions >= len(event_ids))
            or np.any(event_ids[positions] != ids)
        ):
            raise ValueError("Mention without matching event")

    # Build mention offsets
    offsets = np.lib.format.open_memmap(
        output / "mention_offsets.npy",
        mode="w+",
        dtype=np.int64,
        shape=(len(event_ids) + 1,)
    )

    for start in range(0, len(event_ids), 250_000):

        end = min(start + 250_000, len(event_ids))

        offsets[start:end] = np.searchsorted(
            mention_ids,
            event_ids[start:end],
            side="left"
        )

    offsets[-1] = len(mention_ids)
    offsets.flush()

    print("Feature store complete!")

    return output


# ==================================================
# DATASET
# ==================================================

class NewsDataset(IterableDataset):

    def __init__(
        self,
        root,
        index_path,
        shuffle=False,
        seed=42
    ):

        super().__init__()

        self.store = Path(root) / "experiment" / "feature_store"
        self.index_path = Path(index_path)
        self.shuffle = shuffle
        self.seed = seed

    def __iter__(self):

        if torch.utils.data.get_worker_info() is not None:
            raise RuntimeError("Use num_workers=0 for now")

        # Open memory-mapped arrays
        arrays = {
            name: np.load(
                self.store / f"{name}.npy",
                mmap_mode="r"
            )
            for name in [
                "event_ids",
                "event_time",
                "event_num",
                "event_cat",
                "mention_time",
                "mention_num",
                "mention_cat",
                "mention_offsets"
            ]
        }

        rng = np.random.default_rng(self.seed)

        file = pq.ParquetFile(self.index_path)

        columns = [
            "GLOBALEVENTID",
            "timestamp",
            "target"
        ]

        weighted = (
            "sample_weight" in file.schema_arrow.names
        )

        if weighted:
            columns.append("sample_weight")

        row_groups = np.arange(file.num_row_groups)

        if self.shuffle:
            rng.shuffle(row_groups)

        try:

            for group in row_groups:

                for batch in file.iter_batches(
                    batch_size=65_536,
                    row_groups=[int(group)],
                    columns=columns
                ):

                    data = {
                        col: batch.column(
                            batch.schema.get_field_index(col)
                        ).to_numpy(zero_copy_only=False)
                        for col in columns
                    }

                    ids = data["GLOBALEVENTID"].astype(
                        np.int64
                    )

                    times = data["timestamp"].astype(
                        "datetime64[s]"
                    ).astype(np.int64)

                    # Find corresponding event rows
                    event_rows = np.searchsorted(
                        arrays["event_ids"],
                        ids
                    )

                    if (
                        np.any(
                            event_rows >= len(arrays["event_ids"])
                        )
                        or np.any(
                            arrays["event_ids"][event_rows] != ids
                        )
                    ):
                        raise ValueError("Unknown event ID")

                    order = np.arange(len(ids))

                    if self.shuffle:
                        rng.shuffle(order)

                    for i in order:

                        row = event_rows[i]
                        timestamp = times[i]

                        weight = (
                            data["sample_weight"][i]
                            if weighted else 1.0
                        )

                        yield self.make_sample(
                            arrays,
                            row,
                            timestamp,
                            data["target"][i],
                            weight
                        )

        finally:
            file.close()

    @staticmethod
    def make_sample(
        arrays,
        row,
        timestamp,
        target,
        weight
    ):

        # Event age
        event_age = (
            timestamp - arrays["event_time"][row]
        ) / 3600.0

        if event_age <= 0:
            raise ValueError("Event timestamp leakage")

        hour = (timestamp % 86400) / 3600.0
        weekday = (timestamp // 86400 + 3) % 7

        event_time_features = np.array([
            np.log1p(event_age),
            np.sin(2 * np.pi * hour / 24),
            np.cos(2 * np.pi * hour / 24),
            np.sin(2 * np.pi * weekday / 7),
            np.cos(2 * np.pi * weekday / 7)
        ], dtype=np.float32)

        event_num = np.concatenate([
            arrays["event_num"][row],
            event_time_features
        ])

        # Locate mentions belonging to this event
        start = arrays["mention_offsets"][row]
        end = arrays["mention_offsets"][row + 1]

        mention_times = arrays["mention_time"][start:end]

        # Exclude present and future mentions
        end = start + np.searchsorted(
            mention_times,
            timestamp,
            side="left"
        )

        mention_ages = (
            timestamp - arrays["mention_time"][start:end]
        ) / 3600.0

        mention_time_features = np.log1p(
            mention_ages
        ).astype(np.float32).reshape(-1, 1)

        mention_num = np.concatenate([
            arrays["mention_num"][start:end],
            mention_time_features
        ], axis=1)

        return {
            "event_num": torch.tensor(
                event_num, dtype=torch.float32
            ),
            "event_cat": torch.tensor(
                arrays["event_cat"][row],
                dtype=torch.long
            ),
            "mention_num": torch.tensor(
                mention_num, dtype=torch.float32
            ),
            "mention_cat": torch.tensor(
                arrays["mention_cat"][start:end],
                dtype=torch.long
            ),
            "target": torch.tensor(
                target, dtype=torch.float32
            ),
            "sample_weight": torch.tensor(
                weight, dtype=torch.float32
            )
        }


# ==================================================
# COLLATE FUNCTION
# ==================================================

def collate_batch(samples):

    lengths = torch.tensor([
        len(sample["mention_num"])
        for sample in samples
    ])

    mention_num = pad_sequence([
        sample["mention_num"]
        for sample in samples
    ], batch_first=True, padding_value=0)

    mention_cat = pad_sequence([
        sample["mention_cat"]
        for sample in samples
    ], batch_first=True, padding_value=0)

    mention_mask = (
        torch.arange(mention_num.shape[1])[None, :]
        >= lengths[:, None]
    )

    # Event token is never padding
    padding_mask = torch.cat([
        torch.zeros(
            (len(samples), 1),
            dtype=torch.bool
        ),
        mention_mask
    ], dim=1)

    return {
        "event_num": torch.stack([
            s["event_num"] for s in samples
        ]),
        "event_cat": torch.stack([
            s["event_cat"] for s in samples
        ]),
        "mention_num": mention_num,
        "mention_cat": mention_cat,
        "padding_mask": padding_mask,
        "target": torch.stack([
            s["target"] for s in samples
        ]),
        "sample_weight": torch.stack([
            s["sample_weight"] for s in samples
        ])
    }


# ==================================================
# DATALOADER
# ==================================================

from functools import partial


def get_feature_indices(root, active_encoder):

    with open(
        Path(root) / "experiment" / "Encoder.json",
        encoding="utf-8"
    ) as file:
        available = json.load(file)

    indices = {}

    for name, time_dim in [
        ("event", 5),
        ("mention", 1)
    ]:

        all_num = available[f"{name}_numerical"]
        all_cat = available[f"{name}_categorical"]

        active_num = active_encoder[f"{name}_numerical"]
        active_cat = active_encoder[f"{name}_categorical"]

        selected_num = [
            all_num.index(col)
            for col in active_num
        ]

        selected_missing = [
            len(all_num) + i
            for i in selected_num
        ]

        selected_time = list(range(
            2 * len(all_num),
            2 * len(all_num) + time_dim
        ))

        indices[f"{name}_num"] = (
            selected_num
            + selected_missing
            + selected_time
        )

        indices[f"{name}_cat"] = [
            all_cat.index(col)
            for col in active_cat
        ]

    return indices


def collate_selected(samples, indices):

    batch = collate_batch(samples)

    for name, columns in indices.items():

        batch[name] = batch[name].index_select(
            dim=-1,
            index=torch.tensor(
                columns,
                dtype=torch.long
            )
        )

    return batch


def create_dataloader(
    root,
    index_path,
    batch_size,
    shuffle=False,
    seed=42,
    active_encoder=None
):

    dataset = NewsDataset(
        root=root,
        index_path=index_path,
        shuffle=shuffle,
        seed=seed
    )

    collate = collate_batch

    if active_encoder is not None:

        indices = get_feature_indices(
            root,
            active_encoder
        )

        collate = partial(
            collate_selected,
            indices=indices
        )

    return DataLoader(
        dataset,
        batch_size=batch_size,
        collate_fn=collate,
        num_workers=0
    )