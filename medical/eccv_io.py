import os
import re

import numpy as np

from medical.config import ECCV_ROOT


def read_split_lines(split_name, task):
    from medical.config import Config

    config = Config(task)
    split_path = os.path.join(config.split_dir, f'{split_name}.txt')
    if not os.path.isfile(split_path):
        raise FileNotFoundError(split_path)

    entries = []
    with open(split_path, 'r', encoding='utf-8') as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith('#'):
                continue
            entries.append(line)
    return entries


def parse_synapse_entry(name):
    match = re.search(r'(?:case)?(\d{4})', name)
    if match is None:
        raise ValueError(f'Cannot parse Synapse case id from {name!r}')
    case_id = match.group(1)
    slice_match = re.search(r'_slice(\d+)', name)
    slice_idx = int(slice_match.group(1)) if slice_match else None
    return case_id, slice_idx


def _normalize_volume_axes(arr):
    if arr.ndim != 3:
        raise ValueError(f'Expected 3D volume, got shape {arr.shape}')
    if arr.shape[0] == arr.shape[1]:
        return arr
    d_axis = int(np.argmin(arr.shape))
    if d_axis == 0:
        return np.transpose(arr, (1, 2, 0))
    if d_axis == 1:
        return np.transpose(arr, (0, 2, 1))
    return arr


def _normalize_intensity(image):
    image = image.clip(min=-75, max=275)
    image = (image - image.min()) / (image.max() - image.min() + 1e-8)
    return image.astype(np.float32)


def read_synapse_npy(case_id, data_dir=None):
    if data_dir is None:
        from medical.config import Config
        data_dir = Config('synapse').data_dir
    image_path = os.path.join(data_dir, f'{case_id}_image.npy')
    label_path = os.path.join(data_dir, f'{case_id}_label.npy')
    if not os.path.isfile(image_path) or not os.path.isfile(label_path):
        raise FileNotFoundError(f'{image_path} or {label_path}')

    image = np.load(image_path)
    label = np.load(label_path)
    image = _normalize_intensity(image)
    label = label.astype(np.int8)
    return image, label


def read_synapse_h5(case_id, slice_idx=None, data_dir=None):
    import h5py

    if data_dir is None:
        data_dir = os.path.join(ECCV_ROOT, 'Synapse')
    path = os.path.join(data_dir, f'{case_id}.h5')
    if not os.path.isfile(path):
        raise FileNotFoundError(path)

    with h5py.File(path, 'r') as f:
        image = _normalize_volume_axes(f['image'][:])
        label = _normalize_volume_axes(f['label'][:])

    if slice_idx is not None:
        depth = image.shape[2]
        if slice_idx < 0 or slice_idx >= depth:
            raise IndexError(f'Slice {slice_idx} out of range for {path} (depth={depth})')
        image = image[:, :, slice_idx:slice_idx + 1]
        label = label[:, :, slice_idx:slice_idx + 1]

    image = _normalize_intensity(image)
    label = label.astype(np.int8)
    return image, label


def read_amos(data_id, data_dir=None):
    if data_dir is None:
        data_dir = os.path.join(ECCV_ROOT, 'AMOS')
    image_path = os.path.join(data_dir, f'{data_id}_image.npy')
    label_path = os.path.join(data_dir, f'{data_id}_label.npy')
    if not os.path.isfile(image_path) or not os.path.isfile(label_path):
        raise FileNotFoundError(f'{image_path} or {label_path}')

    image = np.load(image_path)
    label = np.load(label_path)
    image = _normalize_intensity(image)
    label = label.astype(np.int8)
    return image, label


def read_sample(entry, task, data_dir=None):
    if task == 'synapse':
        from medical.config import Config
        case_id, slice_idx = parse_synapse_entry(entry)
        if Config('synapse').data_format == 'npy':
            if slice_idx is not None:
                raise ValueError(
                    f'Slice entry {entry!r} is not supported with DHC npy volumes'
                )
            return read_synapse_npy(case_id, data_dir=data_dir)
        return read_synapse_h5(case_id, slice_idx=slice_idx, data_dir=data_dir)
    if task == 'amos':
        return read_amos(entry, data_dir=data_dir)
    raise ValueError(task)
