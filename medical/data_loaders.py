import numpy as np
from torch.utils.data import Dataset
from tqdm import tqdm

from medical.eccv_io import read_sample, read_split_lines
from medical.config import Config


class ECCV_SSL(Dataset):
    def __init__(
        self,
        task,
        split,
        repeat=None,
        transform=None,
        unlabeled=False,
        is_val=False,
        num_cls=1,
    ):
        self.task = task
        self.config = Config(task)
        self.ids_list = read_split_lines(split, task)
        self.repeat = repeat if repeat is not None else len(self.ids_list)
        self.transform = transform
        self.unlabeled = unlabeled
        self.num_cls = num_cls
        self.is_val = is_val
        self.data_list = {}

        print(f'[{task}/{split}] total {self.repeat} samples ({len(self.ids_list)} unique)')

        if self.is_val:
            for data_id in tqdm(self.ids_list, desc=f'cache {split}'):
                image, label = read_sample(
                    data_id, task, data_dir=self.config.data_dir
                )
                self.data_list[data_id] = (image, label)

    def __len__(self):
        return self.repeat

    def _get_data(self, data_id):
        if self.is_val:
            image, label = self.data_list[data_id]
        else:
            image, label = read_sample(
                data_id, self.task, data_dir=self.config.data_dir
            )
        return data_id, image, label

    def __getitem__(self, index):
        index = index % len(self.ids_list)
        data_id = self.ids_list[index]
        _, image, label = self._get_data(data_id)

        if self.unlabeled:
            label = np.zeros_like(label)

        sample = {'image': image, 'label': label}
        if self.transform:
            sample = self.transform(sample)
        return sample
