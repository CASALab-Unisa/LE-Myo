"""Dataset constants and loading of the preprocessed HDF5 windows."""
import os

import h5py
import numpy as np

SEED = 123
N_SUBJECTS = {"DB2": 40, "DB3": 11, "DB6": 10, "DB7": 20}
N_CLASSES = {"DB2": 49, "DB3": 49, "DB6": 7, "DB7": 40}
COMMON_CLASSES = 40                      # exercises B and C, shared by DB2 and DB7
DEFAULT_SUFFIX = "_normx"
DEFAULT_ROOT = os.environ.get("LEMYO_DATA", "data")

# DB2/DB3 number the 8 ring electrodes in the opposite direction to DB7:
# ring electrode i corresponds to (8 - i) mod 8. The other 4 electrodes are unchanged.
RING_HARMONIZATION = np.concatenate([(-np.arange(8)) % 8, np.arange(8, 12)])


def data_dir(root, dataset, suffix=DEFAULT_SUFFIX):
    return os.path.join(root, "%s_400_100%s" % (dataset, suffix))


def h5_path(root, dataset, suffix, modality, split, subject):
    """split: 'Train' (repetitions 1, 3, 4, 6) or 'Test' (repetitions 2, 5)."""
    return os.path.join(data_dir(root, dataset, suffix), "%s%s" % (modality.upper(), split), "s%d.h5" % subject)


def load_h5(path, key, chunk=4096):
    """HDF5 array as float32, converted in chunks to limit the memory peak."""
    with h5py.File(path, "r") as f:
        ds = f[key]
        out = np.empty(ds.shape, dtype=np.float32)
        for i in range(0, ds.shape[0], chunk):
            out[i:i + chunk] = ds[i:i + chunk]
    return out


def load_labels(path):
    """1-based gesture labels."""
    with h5py.File(path, "r") as f:
        return np.asarray(f["Label"][:]).reshape(-1).astype(np.int64)


def load_reps(path):
    """Repetition index of each window (DB6 test files: session * 100 + repetition)."""
    with h5py.File(path, "r") as f:
        return np.asarray(f["Rep"][:]).reshape(-1).astype(np.int64) if "Rep" in f else None


def harmonize(x, modality):
    """Puts DB2/DB3 windows in the DB7 electrode order (sEMG channels and ACC sensors)."""
    if modality == "emg":
        return x[:, :, RING_HARMONIZATION]
    return x.reshape(x.shape[0], x.shape[1], 12, 3)[:, :, RING_HARMONIZATION].reshape(x.shape)


def parse_subjects(spec, n_max):
    """'all', '1-5', '1,4,7' or a mix such as '1-3,7'."""
    if spec == "all":
        return list(range(1, n_max + 1))
    out = []
    for part in spec.split(","):
        part = part.strip()
        if "-" in part:
            a, b = part.split("-")
            out.extend(range(int(a), int(b) + 1))
        elif part:
            out.append(int(part))
    bad = [s for s in out if not 1 <= s <= n_max]
    if bad:
        raise ValueError("participants out of range for this dataset: %s" % bad)
    return out
