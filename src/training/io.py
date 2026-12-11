"""File writes that never change an existing file in place.

Every output is written to a temporary file in the target folder and then renamed onto its path. A path that is a
hard link to another copy of the data is therefore replaced, and the other copy keeps its content.
"""

import json
import os
import tempfile
from contextlib import contextmanager
from pathlib import Path

import numpy as np

UMASK = os.umask(0)
os.umask(UMASK)


@contextmanager
def replacing(path, suffix=""):
    """Yield a temporary path next to path; rename it onto path when the block succeeds."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, name = tempfile.mkstemp(dir=path.parent, prefix=f".{path.name}.", suffix=suffix)
    os.close(fd)
    tmp = Path(name)
    try:
        yield tmp
        os.chmod(tmp, 0o666 & ~UMASK)
        os.replace(tmp, path)
    finally:
        if tmp.exists():
            tmp.unlink()


def save_npz(path, **arrays):
    # np.savez appends ".npz" to a name that does not end with it.
    with replacing(path, ".npz") as tmp:
        np.savez(tmp, **arrays)


def save_npy(path, array):
    with replacing(path, ".npy") as tmp:
        np.save(tmp, array)


@contextmanager
def npy_memmap(path, dtype, shape):
    """An .npy array filled in place in a temporary file, then renamed onto path."""
    with replacing(path, ".npy") as tmp:
        array = np.lib.format.open_memmap(tmp, mode="w+", dtype=dtype, shape=shape)
        yield array
        array.flush()
        del array


def write_text(path, text):
    with replacing(path) as tmp:
        tmp.write_text(text)


def write_json(path, obj):
    write_text(path, json.dumps(obj, indent=2) + "\n")


def write_csv(path, frame, **kwargs):
    with replacing(path) as tmp:
        frame.to_csv(tmp, **kwargs)


def write_parquet(path, frame, **kwargs):
    with replacing(path) as tmp:
        frame.to_parquet(tmp, **kwargs)


def save_torch(path, obj):
    import torch

    with replacing(path) as tmp:
        torch.save(obj, tmp)


def save_booster(path, booster, **kwargs):
    with replacing(path) as tmp:
        booster.save_model(str(tmp), **kwargs)
