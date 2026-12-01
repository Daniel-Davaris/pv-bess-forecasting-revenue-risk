from pathlib import Path
import tempfile
import threading
from contextlib import contextmanager

import lightgbm as lgb
import numpy as np

from EPF.runtime import working_array

@contextmanager
def reusable_bins(data, row_stop, *, params, scratch_dir=None):

    with tempfile.TemporaryDirectory(prefix="shared_bins_", dir=scratch_dir) as directory:
        path = str(Path(directory) / "features.bin")
        base = construct_dataset(data, 0, row_stop, np.arange(data.shape[1]),
                                 label=np.zeros(row_stop, dtype=np.float32),
                                 params=params, scratch_dir=directory)
        base.save_binary(path)
        del base
        local = threading.local()

        def dataset_for_label(label):
            if not hasattr(local, "dataset"):
                local.dataset = lgb.Dataset(path, params=params, free_raw_data=True).construct()
            local.dataset.set_label(np.asarray(label, dtype=np.float32))
            return local.dataset

        yield dataset_for_label

def construct_dataset(data, row_start, row_stop, columns, *, label, params,
                      reference=None, scratch_dir=None, batch_rows=4096):

    columns = np.asarray(columns, dtype=np.int64)
    with tempfile.TemporaryDirectory(prefix="search_matrix_", dir=scratch_dir) as directory:
        matrix = working_array(Path(directory) / "matrix.dat", dtype=np.float32,
                               mode="w+", shape=(row_stop - row_start, len(columns)))
        try:
            for start in range(row_start, row_stop, batch_rows):
                stop = min(start + batch_rows, row_stop)
                matrix[start - row_start:stop - row_start] = data[start:stop][:, columns]
            return lgb.Dataset(matrix, label=label, params=params, reference=reference,
                               free_raw_data=True).construct()
        finally:
            if getattr(matrix, "_mmap", None) is not None:
                matrix._mmap.close()
            del matrix
