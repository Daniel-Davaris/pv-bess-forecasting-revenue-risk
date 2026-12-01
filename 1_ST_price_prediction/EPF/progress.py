from __future__ import annotations

from contextlib import contextmanager
import hashlib
import json
import os
from pathlib import Path
import threading
import uuid

from tqdm.auto import tqdm as _UIBar

_EVENT_LOCK = threading.RLock()

class tqdm(_UIBar):

    def __init__(self, *args, **kwargs):
        self._epf_id = uuid.uuid4().hex
        self._epf_events = os.environ.get('EPF_PROGRESS_FILE')
        kwargs.setdefault('mininterval', .5)
        kwargs.setdefault('disable', False)
        super().__init__(*args, **kwargs)
        self._emit('open')

    def _emit(self, action):
        if not self._epf_events or not hasattr(self, 'n'):
            return
        event = {'id': self._epf_id, 'action': action, 'n': float(self.n),
                 'total': float(self.total) if self.total is not None else None,
                 'desc': str(self.desc), 'unit': self.unit,
                 'postfix': str(self.postfix or '')}
        with _EVENT_LOCK:
            with open(self._epf_events, 'a') as output:
                output.write(json.dumps(event) + '\n')

    def display(self, *args, **kwargs):
        if self._epf_events:
            self._emit('update')
            return
        return super().display(*args, **kwargs)

    def close(self):
        active = not getattr(self, 'disable', True)
        super().close()
        if active:
            self._emit('close')

class ProgressRelay:

    def __init__(self, path, component):
        self.path, self.component = Path(path), component
        self.bars = {}
        self.stop = threading.Event()
        self.error = None

    def __enter__(self):
        self.path.write_text('')
        self.thread = threading.Thread(target=self._follow, daemon=True)
        self.thread.start()
        return self

    def _consume(self, line):
        event = json.loads(line)
        key = event['id']
        bar = self.bars.get(key)
        if bar is None:
            bar = _UIBar(total=event['total'], desc=f"{self.component} · {event['desc']}",
                         unit=event['unit'], mininterval=.5, leave=False)
            self.bars[key] = bar
        bar.total = event['total']
        bar.n = event['n']
        bar.set_description_str(f"{self.component} · {event['desc']}", refresh=False)
        bar.set_postfix_str(event.get('postfix', ''), refresh=False)
        bar.refresh()
        if event['action'] == 'close':
            bar.close()
            del self.bars[key]

    def _follow(self):
        try:
            with self.path.open() as stream:
                while True:
                    position = stream.tell()
                    line = stream.readline()
                    if line.endswith('\n'):
                        self._consume(line)
                        continue
                    stream.seek(position)
                    if self.stop.is_set():
                        break
                    self.stop.wait(.2)
        except Exception as error:
            self.error = error

    def __exit__(self, exc_type, exc, tb):
        self.stop.set()
        self.thread.join(timeout=5)
        for bar in self.bars.values():
            if exc_type:
                bar.set_description_str(f'{self.component} · interrupted', refresh=False)
            bar.close()
        if self.error:
            print(f'Live progress unavailable for {self.component}: {self.error}. Full output remains in the log.')

class NotebookProgress:
    def __init__(self, shell, path):
        self.shell = shell
        notebook = json.loads(Path(path).read_text())
        sources = [''.join(c['source']).strip() for c in notebook['cells']
                   if c['cell_type'] == 'code' and ''.join(c['source']).strip()]
        self.lookup = {}
        for i, source in enumerate(sources):
            self.lookup.setdefault(hashlib.sha256(source.encode()).hexdigest(), []).append(i)
        self.done = set()
        self.bar = tqdm(total=len(sources), desc=Path(path).stem, unit='cell')
        shell.events.register('post_run_cell', self.after)

    def after(self, result):
        source = getattr(getattr(result, 'info', None), 'raw_cell', '').strip()
        indices = self.lookup.get(hashlib.sha256(source.encode()).hexdigest(), [])
        index = next((i for i in indices if i not in self.done), None)
        if index is None:
            return
        if result.error_before_exec or result.error_in_exec:
            self.bar.set_description_str(self.bar.desc + ' FAILED')
            self.close()
            return
        self.done.add(index)
        self.bar.update(len(self.done) - self.bar.n)
        if len(self.done) == self.bar.total:
            self.close()

    def close(self):
        try:
            self.shell.events.unregister('post_run_cell', self.after)
        except ValueError:
            pass
        self.bar.close()

def start_notebook_progress(relative):

    from IPython import get_ipython
    from EPF.runtime import ROOT
    shell = get_ipython()
    if shell is None:
        return
    old = getattr(shell, '_epf_notebook_progress', None)
    if old is not None:
        old.close()
    shell._epf_notebook_progress = NotebookProgress(shell, ROOT / relative)

@contextmanager
def resource_display(bar):

    import psutil
    stop = threading.Event()
    def refresh():
        psutil.cpu_percent()
        while not stop.wait(1):
            bar.set_postfix_str(f'CPU {psutil.cpu_percent():.0f}% | RAM {psutil.virtual_memory().percent:.0f}%')
    thread = threading.Thread(target=refresh, daemon=True)
    thread.start()
    try:
        yield
    finally:
        stop.set()
        thread.join(timeout=2)
