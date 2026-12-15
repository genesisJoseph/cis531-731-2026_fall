"""Memory-light loading of the silver Parquet splits.

The full train split (413,378 x 434) peaks at ~4 GB when read with pandas as float64,
which does not fit an 8 GB laptop or a 5 GB container next to a model. This reader streams
the file in batches and stores every numeric feature as float32 (half the memory).
Text columns stay text. Tree models bin values anyway, and float32 keeps ~7 significant
digits, which is far more precision than any feature in this dataset carries.
"""
import gc

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

KEYS = ("TransactionID", "TransactionDT", "isFraud")


def load_silver(path, columns=None, batch_size=50_000):
    pf = pq.ParquetFile(path)
    parts = []
    for batch in pf.iter_batches(batch_size=batch_size, columns=columns):
        arrays, names = [], []
        for name, col in zip(batch.schema.names, batch.columns):
            t = col.type
            if name not in KEYS and (pa.types.is_floating(t) or pa.types.is_integer(t)):
                col = col.cast(pa.float32())
            arrays.append(col); names.append(name)
        parts.append(pa.RecordBatch.from_arrays(arrays, names=names).to_pandas())
    df = pd.concat(parts, ignore_index=True)
    del parts; gc.collect()
    return df


def text_columns(df):
    return [c for c in df.columns if not pd.api.types.is_numeric_dtype(df[c]) and c not in KEYS]
