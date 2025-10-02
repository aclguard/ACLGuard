import h5py
import pytorch_lightning
import torch
import torch.nn as nn
import numpy as np
from torch.utils.data import Dataset, DataLoader
from ml.utils import normalize_and_concat
from ml.config import *
import matplotlib.pyplot as plt
import pytorch_lightning as pl
from scipy import interpolate as sp

LEFT_TRIAL_NAMES = ['CTL', 'PTL', 'SJL', 'DJ']
RIGHT_TRIAL_NAMES = ['CTR', 'PTR', 'SJR', 'DJ', 'PT', 'CT', 'SJ']

class ACLDataset(Dataset):
    def __init__(self, data_path, subj_group):
        self.data_path = data_path
        self.subj_group = subj_group

        self.trial_list = []
        self.trial_l_flag = []
        self.trial_r_flag = []
        with h5py.File(self.data_path, 'r') as f:
            for subj in self.subj_group:
                for task in f[subj].keys():
                    if 'CALI' not in task and 'FABRIC' not in task:
                        for trial in f[f'{subj}/{task}'].keys():
                            # we get 'bsp', 'depth', 'id_l', 'id_r', 'ik', 'imu' under trials group
                            self.trial_list.append(f'{subj}/{task}/{trial}/')
                            # 1 for left, 2 for right, 3 for both
                            self.trial_l_flag.append(task in LEFT_TRIAL_NAMES)
                            self.trial_r_flag.append(task in RIGHT_TRIAL_NAMES)
        self.bsp_path = config['bsp_path']
        self.depth_path = config['depth_path']
        self.data_len = len(self.trial_list)
        
    def __getitem__(self, index):
        # print(index, self.trial_list[index])
        subj = self.trial_list[index].split('/')[0]
        whole_height = BH[subj[:3]]
        # with (h5py.File(self.data_path, 'r'), h5py.File(self.bsp_path)) as (f, f1):
        with h5py.File(self.data_path, 'r') as f:
            with h5py.File(self.bsp_path, 'r') as f1:
                with h5py.File(self.depth_path, 'r') as f2:
                    whole_mass = np.sum(f[f'{self.trial_list[index]}bsp/mass'][:])
                    acc = np.array(f[f'{self.trial_list[index]}acc'])[:]
                    gyr = np.array(f[f'{self.trial_list[index]}gyr'])[:]
                    rot = np.array(f[f'{self.trial_list[index]}rot'])[:]
                    # att = np.array(f[f'{self.trial_list[index]}att'])[:]
                    att = np.zeros_like(acc)
                    ik = np.array(f[f'{self.trial_list[index]}ik'])[:, :24]
                    ik[:, 3:] = np.deg2rad(ik[:, 3:]) # convert to radian
                    id_data = np.array(f[f'{self.trial_list[index]}id'])[:, :] / whole_mass # essential
                    contact = np.array(f[f'{self.trial_list[index]}contact'])[:]
                    measure = np.array(f[f'{self.trial_list[index]}measure'])[:]
                    grf_data = np.array(f[f'{self.trial_list[index]}grf'])[:, :6]
                    # r_cop_zeroidx = np.where(grf_data[:, 1] < 30)[0]
                    # l_cop_zeroidx = np.where(grf_data[:, 4] < 30)[0]
                    grf_data = grf_data / whole_mass
                    # grf_data[~r_cop_zeroidx, 1] -= 9.81
                    # grf_data[~l_cop_zeroidx, 4] -= 9.81

                    cop_data = np.concatenate([
                        np.array(f[f'{self.trial_list[index]}grf'])[:, 6:9] - ik[:, :3],
                        np.array(f[f'{self.trial_list[index]}grf'])[:, 9:12] - ik[:, :3],
                    ], axis=1)
                    cop_data[:, 1] += whole_height / 2
                    cop_data[:, 4] += whole_height / 2
                    mass_mat_data = np.array(f[f'{self.trial_list[index]}mass_mat'])[:, :] / whole_mass

                    # print(grf_data.shape, ik.shape, id_data.shape)
                    if subj == 'PYHC':
                        bsp = np.concatenate([
                            f[f'{self.trial_list[index]}bsp/inertia'][:][[0, 1, 2, 5, 7, 8, 11, 13], :3] * 100,
                            f[f'{self.trial_list[index]}bsp/mass'][:][[0, 1, 2, 5, 7, 8, 11, 13]].reshape(-1, 1),
                            f[f'{self.trial_list[index]}bsp/mass_center'][:][[0, 1, 2, 5, 7, 8, 11, 13], :2] * 10,
                        ], axis=1).reshape(-1)
                    else:
                        bsp = np.concatenate([
                            f1[f'{subj[:3]}/inertia'][:] * 10, #(24)
                            f1[f'{subj[:3]}/mass'][:], # (8)
                            f1[f'{subj[:3]}/com'][:] * 10, # (11)
                        ], axis=0)

                    assert bsp.shape[0] == 43

                    # depth = np.array(f2[f'{subj}/points'])[:].reshape(-1) # [3000, 3] -> [9000]
                    depth = np.zeros(9000)
                    # depth = np.array(f[f'{self.trial_list[index]}depth'])

                    src_key_padding_masks = torch.zeros(acc.shape[0], dtype=torch.bool)


                    return \
                        torch.tensor(acc, dtype=torch.float32), \
                        torch.tensor(gyr, dtype=torch.float32), \
                        torch.tensor(rot, dtype=torch.float32), \
                        torch.tensor(att, dtype=torch.float32), \
                        self.trial_l_flag[index], \
                        self.trial_r_flag[index], \
                        torch.tensor(ik, dtype=torch.float32), \
                        torch.tensor(id_data, dtype=torch.float32), \
                        torch.tensor(contact, dtype=torch.float32), \
                        torch.tensor(measure, dtype=torch.float32), \
                        torch.tensor(grf_data, dtype=torch.float32), \
                        torch.tensor(cop_data, dtype=torch.float32), \
                        torch.tensor(mass_mat_data, dtype=torch.float32), \
                        torch.tensor(bsp, dtype=torch.float32), \
                        torch.tensor(depth, dtype=torch.float32), \
                        torch.tensor(whole_mass, dtype=torch.float32), \
                        torch.tensor(whole_height, dtype=torch.float32), \
                        self.trial_list[index],\
                        src_key_padding_masks
        
    def get_kam_mean_bin(self):
        # get the mean distribution of KAMs
        kam_l_mean_list = []
        kam_r_mean_list = []
        with h5py.File(self.data_path, 'r') as f:
            for trial in self.trial_list:
                subj, task, _ , _ = trial.split('/')
                measure = np.array(f[f'{trial}measure'])[:]
                id_data = np.array(f[f'{trial}id'])[:]
                mass = np.sum(f[f'{trial}bsp/mass'][:])
                kam_l_mean = np.mean(id_data[measure[:, 0] == 1, 0]/mass)
                kam_r_mean = np.mean(id_data[measure[:, 0] == 2, 0]/mass)
                if task in LEFT_TRIAL_NAMES:
                    kam_l_mean_list.append(kam_l_mean)
                if task in RIGHT_TRIAL_NAMES:
                    kam_r_mean_list.append(kam_r_mean)
        # now, compute the bins and corresponding weights
        kam_l_mean_list = np.array(kam_l_mean_list)
        kam_r_mean_list = np.array(kam_r_mean_list)

        # compute the bins
        l_bins = np.linspace(kam_l_mean_list.min(), kam_l_mean_list.max(), 10)
        l_weight = 1/(np.histogram(kam_l_mean_list, bins=l_bins, density=True)[0] + 1e-3)

        r_bins = np.linspace(kam_r_mean_list.min(), kam_r_mean_list.max(), 10)
        r_weight = 1/(np.histogram(kam_r_mean_list, bins=r_bins, density=True)[0] + 1e-3)
        return (l_bins, l_weight), (r_bins, r_weight)

                    
    def collate_fn(batch):
        
        acc, gyr, rot, att, l_flag, r_flag, ik, id_data, contact, measure, grf, cop, mass_mat, bsp, depth, mass, height, trial_name,src_key_padding_masks = zip(*batch)
        seq_len = [len(i) for i in acc]

        acc = torch.nn.utils.rnn.pad_sequence(acc, batch_first=True, padding_value=0)
        gyr = torch.nn.utils.rnn.pad_sequence(gyr, batch_first=True, padding_value=0)
        rot = torch.nn.utils.rnn.pad_sequence(rot, batch_first=True, padding_value=0)
        att = torch.nn.utils.rnn.pad_sequence(att, batch_first=True, padding_value=0)
        ik = torch.nn.utils.rnn.pad_sequence(ik, batch_first=True, padding_value=0)
        id_data = torch.nn.utils.rnn.pad_sequence(id_data, batch_first=True, padding_value=0)
        grf = torch.nn.utils.rnn.pad_sequence(grf, batch_first=True, padding_value=0)
        cop = torch.nn.utils.rnn.pad_sequence(cop, batch_first=True, padding_value=0)
        mass_mat = torch.nn.utils.rnn.pad_sequence(mass_mat, batch_first=True, padding_value=0)
        contact = torch.nn.utils.rnn.pad_sequence(contact, batch_first=True, padding_value=0)
        measure = torch.nn.utils.rnn.pad_sequence(measure, batch_first=True, padding_value=0)
        src_key_padding_masks = torch.nn.utils.rnn.pad_sequence(src_key_padding_masks, batch_first=True, padding_value=1)
        l_flag = torch.tensor(l_flag)
        r_flag = torch.tensor(r_flag)
        bsp = torch.stack(bsp, dim=0)
        depth = torch.stack(depth, dim=0)
        mass = torch.tensor(mass)
        height = torch.tensor(height)
        trial_name = list(trial_name)

        # generate src_key_padding_masks
        
        
    
        return acc, gyr, rot, att, ik, id_data, contact, l_flag, r_flag, measure, grf, cop, mass_mat, src_key_padding_masks, depth, bsp, mass, height, trial_name, seq_len

    def __len__(self):
        return self.data_len
    

if __name__ == '__main__':
    # dataset = ACLDataset('/home/ybc/ACLGuard/dataproc/1101.h5', ['ZSX'])
    dataset = ACLDataset('/home/baichenyang/ACLGuard/ml/data/acl_hi_newthres.h5', ['ZSX'])
    print(dataset[0])
    # print(dataset[0][0].shape, dataset[0][1].shape, dataset[0][2].shape, dataset[0][3].shape, dataset[0][4].shape, dataset[0][5].shape, dataset[0][6].shape, dataset[0][7].shape, dataset[0][8].shape, dataset[0][9].shape, dataset[0][10].shape)
    # dataloader = DataLoader(dataset, batch_size=1, shuffle=True, collate_fn=ACLDataset.collate_fn)

    # for i, data in enumerate(dataloader):
    #     for it in range(len(data)):
    #         print(data[it].shape if type(data[it]) != list else data[it])

    #     print(normalize_and_concat(data[0], data[1]).shape)
    #     break