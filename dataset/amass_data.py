import torch
from torch.utils.data import Dataset, DataLoader
import numpy as np
from ml.config import *
import pytorch_lightning as pl
import h5py 

class AMASSDataset(Dataset):
    def __init__(self, data_path, subj_group):
        self.data_path = data_path
        self.subj_group = subj_group
        self.trial_list = []

        with h5py.File(self.data_path, 'r') as f:
            for subj in self.subj_group:
                for trial in f[subj].keys():
                    if len(f[f'{subj}/{trial}/acc']) > 0:
                        self.trial_list.append(f'{subj}/{trial}/')

        self.data_len = len(self.trial_list)


    def __getitem__(self, index):
        with h5py.File(self.data_path, 'r') as f:
            acc = np.array(f[f'{self.trial_list[index]}acc'])
            rot = np.array(f[f'{self.trial_list[index]}rot'])
            p = np.array(f[f'{self.trial_list[index]}p'])[:, :24]


            # p[:, 3:] = np.rad2deg(p[:, 3:])

            # set subtalar and mtp angle to 0
            for idx in [19, 20, 22, 23]:
               p[:, idx] -= p[:, idx]

            return \
                torch.tensor(acc, dtype=torch.float32), \
                torch.tensor(rot, dtype=torch.float32), \
                torch.tensor(p, dtype=torch.float32), \

    def collate_fn(batch):
        acc, rot, ik = zip(*batch)
        seq_len = [len(i) for i in acc]

        acc = torch.nn.utils.rnn.pad_sequence(acc, batch_first=True, padding_value=0)
        rot = torch.nn.utils.rnn.pad_sequence(rot, batch_first=True, padding_value=0)
        ik = torch.nn.utils.rnn.pad_sequence(ik, batch_first=True, padding_value=0)
    
        return acc, rot, ik, seq_len
        
    def __len__(self):
        return self.data_len
