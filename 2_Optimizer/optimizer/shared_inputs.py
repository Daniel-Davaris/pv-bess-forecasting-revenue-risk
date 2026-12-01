import json
from pathlib import Path

import numpy as np
import pandas as pd

def write_shared_inputs(inputs, directory):
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    metadata = {'settings': inputs['settings'], 'items': inputs['items'], 'tables': {}, 'aliases': {}}
    seen = {}
    for name in ('dataset', 'price_actual', 'price_predicted', 'price_vintages', 'generation', 'bess_sizes'):
        frame = inputs.get(name)
        if frame is None:
            continue
        if id(frame) in seen:
            metadata['aliases'][name] = seen[id(frame)]
            continue
        seen[id(frame)] = name
        index_names = list(frame.index.names) if isinstance(frame.index, pd.MultiIndex) else None
        if index_names:
            frame = frame.reset_index()
        columns = []
        for position, column in enumerate(frame.columns):
            series = frame[column]
            entry = {'name': column, 'file': f'{name}-{position}.npy'}
            if isinstance(series.dtype, pd.CategoricalDtype) or pd.api.types.is_string_dtype(series.dtype) or series.dtype == object:
                values = pd.Categorical(series)
                entry['categories'] = values.categories.tolist()
                entry['ordered'] = values.ordered
                array = values.codes
            else:
                array = series.to_numpy(copy=False)
            np.save(directory / entry['file'], array, allow_pickle=False)
            columns.append(entry)
        metadata['tables'][name] = {'columns': columns, 'index_names': index_names}
    path = directory / 'inputs.json'
    path.write_text(json.dumps(metadata, default=lambda value: value.item()), encoding='utf-8')
    return path

def read_shared_inputs(path):
    path = Path(path)
    metadata = json.loads(path.read_text(encoding='utf-8'))
    inputs = {'settings': metadata['settings'], 'items': [tuple(item) for item in metadata['items']],
              'price_vintages': None}
    for name, table in metadata['tables'].items():
        columns = {}
        for column in table['columns']:
            values = np.load(path.parent / column['file'], mmap_mode='r', allow_pickle=False)
            if 'categories' in column:
                values = pd.Categorical.from_codes(values, categories=column['categories'], ordered=column['ordered'])
            columns[column['name']] = values
        frame = pd.DataFrame(columns, copy=False)
        if table['index_names']:
            frame = frame.set_index(table['index_names'])
        inputs[name] = frame
    for name, target in metadata['aliases'].items():
        inputs[name] = inputs[target]
    return inputs
