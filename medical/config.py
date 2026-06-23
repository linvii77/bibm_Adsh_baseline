import os

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

ECCV_ROOT = os.environ.get(
    'ECCV_ROOT',
    os.path.expanduser('~/Desktop/ECCV'),
)

SYNAPSE_DATA_ROOT = os.environ.get(
    'SYNAPSE_DATA_ROOT',
    os.path.join(PROJECT_ROOT, 'synapse_data'),
)


class Config:
    def __init__(self, task):
        self.task = task
        self.eccv_root = ECCV_ROOT
        if task == 'synapse':
            self.data_dir = os.path.join(SYNAPSE_DATA_ROOT, 'npy')
            self.split_dir = os.path.join(SYNAPSE_DATA_ROOT, 'splits')
            self.eval_split = 'eval'
            self.data_format = 'npy'
            self.patch_size = (64, 128, 128)
            self.num_cls = 14
            self.num_channels = 1
            self.n_filters = 32
            self.early_stop_patience = 100
        elif task == 'amos':
            self.data_dir = os.path.join(ECCV_ROOT, 'AMOS')
            self.split_dir = os.path.join(ECCV_ROOT, 'amos_splits')
            self.eval_split = 'eval'
            self.patch_size = (64, 128, 128)
            self.num_cls = 16
            self.num_channels = 1
            self.n_filters = 32
            self.early_stop_patience = 50
        else:
            raise ValueError(f'Unknown task: {task}')
