import numpy as np
import pandas as pd
import pyarrow.dataset as ds
import pyarrow.parquet as pq
from EPF.runtime import memory_budget
from EPF.progress import tqdm

class TrainingInputs:
    def __init__(self, path, index, index_column, masks, settings, batch_rows=10_000):
        self.path, self.index_column, self.batch_rows = path, index_column, batch_rows
        self.predicate = (((ds.field(index_column) >= settings.TRAIN_START)
                           & (ds.field(index_column) < settings.TRAIN_END))
                          | ((ds.field(index_column) >= settings.VALID_START)
                             & (ds.field(index_column) < settings.TEST_START)))
        self.index = index[((index >= settings.TRAIN_START) & (index < settings.TRAIN_END))
                           | ((index >= settings.VALID_START) & (index < settings.TEST_START))]
        columns = sorted({name for frame in masks.values()
                          for name in frame.loc[frame.filter(regex=r'^h\d+$').any(axis=1), 'feature']})
        self.positions = {name: i for i, name in enumerate(columns)}
        self.values = None
        size = len(self.index) * len(columns) * 4
        if size <= memory_budget() * .20:
            values = np.empty((len(self.index), len(columns)), dtype=np.float32)
            written = 0
            for batch in tqdm(self._read(columns), total=(len(self.index)+batch_rows-1)//batch_rows,
                              desc='Caching training features', unit='batch', leave=False):
                end = written + len(batch)
                if not batch.index.equals(self.index[written:end]):
                    raise ValueError('Training input cache timestamp order differs from feature index')
                values[written:end] = batch.to_numpy(dtype=np.float32, copy=False)
                written = end
            if written != len(self.index):
                raise ValueError('Training input cache has missing rows')
            values.flags.writeable = False
            self.values = values
            print(f'Shared training feature cache: {size/2**30:.2f} GiB; {len(columns):,} columns', flush=True)
        else:
            print('Training input cache exceeds RAM allowance; streaming selected columns instead.', flush=True)

    def _read(self, columns):
        batches = ds.dataset(self.path, format='parquet').scanner(
            columns=list(columns)+[self.index_column], filter=self.predicate,
            batch_size=self.batch_rows, batch_readahead=1, fragment_readahead=1).to_batches()
        for batch in batches:
            if batch.num_rows:
                yield batch.to_pandas()

    def batches(self, columns):
        if self.values is None:
            yield from self._read(columns)
            return
        positions = [self.positions[c] for c in columns]
        for first in range(0, len(self.index), self.batch_rows):
            stop = min(first+self.batch_rows, len(self.index))

            yield pd.DataFrame(self.values[first:stop, positions], index=self.index[first:stop], columns=columns)

class TargetInputs:
    def __init__(self, paths):
        self.paths, self.values = paths, {}
        size = sum(pq.ParquetFile(p).metadata.num_rows * len(pq.read_schema(p).names) * 4
                   for p in paths.values())
        if size <= memory_budget() * .10:
            for key, path in tqdm(paths.items(), desc='Caching training targets', unit='file', leave=False):
                frame = pd.read_parquet(path).astype(np.float32)
                values = frame.to_numpy(copy=True)
                values.flags.writeable = False
                self.values[key] = (values, {c: i for i, c in enumerate(frame.columns)})
            print(f'Shared training target cache: approximately {size/2**30:.2f} GiB', flush=True)

    def column(self, key, name):
        if key in self.values:
            values, columns = self.values[key]
            return values[:, columns[name]].copy()
        return pd.read_parquet(self.paths[key], columns=[name])[name].to_numpy(dtype=np.float32, copy=True)
