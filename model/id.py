import torch
import torch.nn as nn
from ml.utils import normalize_and_concat
from ml.config import *
from ml.model.rnn import *
import pytorch_lightning as pl
from torchmetrics import MeanSquaredError as MSE
from torchmetrics import R2Score as R2
import numpy as np
import matplotlib.pyplot as plt
from torchmetrics.functional import mean_squared_error as mse_fn
from ml.model.ik import IKModule
from ml.model.ode import *
import math
from torch.nn.modules.loss import _Loss
from rotary_embedding_torch import RotaryEmbedding
from ml.model.ikf import IKFModule
import h5py
import time
from ml.model.module import *
from ml.model.resunet import *
from ml.model.model import *
from ml.model.loss import *

class ACLModule(pl.LightningModule):
    def __init__(self, ckpt_path, subj, fig_save_path=None, fig_save_freq=20, cali_dist=None, ik_ckpt_path=None, param = None):
        super().__init__()
        # optimization and metrics
        # self.criterion = nn.MSELoss(reduction='none')
        self.criterion = SmoothQuadraticLoss(delta=1.0)
        self.weighted_criterion = WeightedSmoothQuadraticLoss(delta=0.5)
        self.peak_loss = PeakRMSELoss(window_size=10)
        self.wing_loss = WingLoss()
        self.pr_loss = PearsonCorrelationLoss()
        self.rmse = mse_fn
        self.r_r = pearson_correlation
        self.r_l = pearson_correlation
        self.r2_l = R2()
        self.r2_r = R2()
        self.r2_contact = pearson_correlation
        self.criterion_contact = nn.BCEWithLogitsLoss()
        self.fig_save_path = fig_save_path
        self.fig_save_freq = fig_save_freq
        self.train_save_freq = config['train_save_freq']
        self.param = param

        self.ikf_model = IKFModule.load_from_checkpoint(ckpt_path, subj=subj, ckpt_path=ik_ckpt_path)
        # self.ikf_model.freeze()

        self.pose_map_l = nn.Sequential(
            nn.Linear(24, 16),
            nn.LayerNorm(16),
            nn.LeakyReLU(),
            nn.Linear(16, 16),
        )
        self.pose_map_r = nn.Sequential(
            nn.Linear(24, 16),
            nn.LayerNorm(16),
            nn.LeakyReLU(),
            nn.Linear(16, 16),
        )

        self.motion_embed_kam_l = nn.Sequential(
            ResUNet1D(60, 16),
            nn.LeakyReLU(16),
            nn.Dropout(0.2),
        )

        self.motion_embed_kam_r = nn.Sequential(
            ResUNet1D(60, 16),
            nn.LeakyReLU(16),
            nn.Dropout(0.2),
        )

        self.motion_embed_grf = nn.Sequential(
            ResUNet1D(105, 16),
            nn.LeakyReLU(16),
            nn.Dropout(0.2),
        )

        self.motion_embed_mass_mat = nn.Sequential(
            ResUNet1D(105, 16),
            nn.LeakyReLU(16),
            nn.Dropout(0.2),
        )

        self.motion_embed_kaa_l = nn.Sequential(
            ResUNet1D(60, 16),
            nn.LeakyReLU(16),
            nn.Dropout(0.2),
        )

        self.motion_embed_kaa_r = nn.Sequential(
            ResUNet1D(60, 16),
            nn.LeakyReLU(16),
            nn.Dropout(0.2),
        )

        self.kaa_l_model = nn.GRU(40, 40, batch_first=True)
        self.kaa_r_model = nn.GRU(40, 40, batch_first=True)
        self.kaa_l_encode = nn.Sequential(
            nn.Linear(40, 16),
            nn.LayerNorm(16),
            nn.LeakyReLU()
        )
        self.kaa_r_encode = nn.Sequential(
            nn.Linear(40, 16),
            nn.LayerNorm(16),
            nn.LeakyReLU()
        )
        self.kaa_l_map = nn.Linear(16, 1)
        self.kaa_r_map = nn.Linear(16, 1)

        self.grf_model = nn.GRU(48, 40, batch_first=True)

        self.grf_encode = nn.Sequential(
            nn.Linear(40, 16),
            nn.LayerNorm(16),
            nn.LeakyReLU()
        )

        self.cop_encode = nn.Sequential(
            nn.Linear(40, 16),
            nn.LayerNorm(16),
            nn.LeakyReLU()
        )

        self.grf_map = nn.Linear(16, 6)
        self.cop_map = nn.Linear(16, 6)

        self.mass_mat_model = nn.GRU(48, 40, batch_first=True)
        self.mass_mat_encode = nn.Sequential(
            nn.Linear(40, 16),
            nn.LayerNorm(16),
            nn.LeakyReLU(),
        )
        self.mass_mat_map = nn.Linear(16, 24*24)

        self.base_kam_model_l = nn.GRU(40, 32, batch_first=True)
        self.base_kam_model_r = nn.GRU(40, 32, batch_first=True)

        self.bsp_kam_l_switch = nn.Sequential(
            nn.LayerNorm(68),
            nn.Linear(68, 16),
            nn.LayerNorm(16),
            nn.LeakyReLU(),
            nn.Linear(16, 6),
            nn.Softmax(dim=-1)
        )
        self.bsp_kam_r_switch = nn.Sequential(
            nn.LayerNorm(68),
            nn.Linear(68, 16),
            nn.LayerNorm(16),
            nn.LeakyReLU(),
            nn.Linear(16, 6),
            nn.Softmax(dim=-1)
        )

        self.kam_l_model = nn.ModuleList([
            nn.Sequential(
                nn.LayerNorm(64),
                nn.Linear(64, 16),
                nn.LayerNorm(16),
                nn.LeakyReLU(),
                nn.Linear(16, 8),
                nn.LayerNorm(8),
                nn.LeakyReLU(),
                nn.Linear(8, 1)
            ) for _ in range(6)
        ])

        self.kam_r_model = nn.ModuleList([
            nn.Sequential(
                nn.LayerNorm(64),
                nn.Linear(64, 16),
                nn.LayerNorm(16),
                nn.LeakyReLU(),
                nn.Linear(16, 8),
                nn.LayerNorm(8),
                nn.LeakyReLU(),
                nn.Linear(8, 1)
            ) for _ in range(6)
        ])

        self.personal_encode = nn.Sequential(
            nn.Linear(67, 8),
            nn.LeakyReLU(),
            nn.Linear(8, 8)
        )
        self.personal_encode_l = nn.Sequential(
            nn.Linear(67, 8),
            nn.LeakyReLU(),
            nn.Linear(8, 8)
        )

        self.personal_encode_r = nn.Sequential(
            nn.Linear(67, 8),
            nn.LeakyReLU(),
            nn.Linear(8, 8)
        )

        self.film_generator_l = nn.Linear(8 + 24, 32 * 2)
        self.film_generator_r = nn.Linear(8 + 24, 32 * 2)
       
        # 添加融合注意力机制
        self.feature_attention_l = nn.MultiheadAttention(
            embed_dim=64,  # 特征维度
            num_heads=2,   # 注意力头数
            dropout=0.1,   # dropout率
            batch_first=True  # 批次在前
        )
        
        self.feature_attention_r = nn.MultiheadAttention(
            embed_dim=64,  # 特征维度
            num_heads=2,   # 注意力头数
            dropout=0.1,   # dropout率
            batch_first=True  # 批次在前
        )


        # 特征融合后的LayerNorm
        self.feature_norm_l = nn.LayerNorm(64)
        self.feature_norm_r = nn.LayerNorm(64)

        # cached outputs
        self.training_step_outputs = []
        self.validation_step_outputs = []
        self.test_step_outputs = []
        self.sigmoid = nn.Sigmoid()
        self.init_weight()

        self.automatic_optimization = False
        self.subj = subj
        self.bodynode_list = ['pelvis', 'femur_l', 'femur_r', 'tibia_l', 'tibia_r', 'calcn_l', 'calcn_r', 'torso']


    def forward(self, x, acc, gyr, rot, att, bsp, height, mass, seq_len, src_key_padding_masks):
        # start = time.time()
        leaf_joint, full_joint, pose, contact = self.ikf_model(x, acc, gyr, rot, bsp, seq_len) # pose: [N, L, 24]

        acc_l = acc[:, :, [0, 1, 3, 5], :] # [N, L, 4, 3]
        gyr_l = gyr[:, :, [0, 1, 3, 5], :] # [N, L, 4, 3]
        rot_l = rot[:, :, [0, 1, 3, 5], :, :] # [N, L, 4, 3, 3]

        acc_r = acc[:, :, [0, 2, 4, 6], :] # [N, L, 4, 3]
        gyr_r = gyr[:, :, [0, 2, 4, 6], :] # [N, L, 4, 3]
        rot_r = rot[:, :, [0, 2, 4, 6], :, :] # [N, L, 4, 3, 3]

        mot_gcn_l = torch.cat([acc_l.flatten(3), gyr_l.flatten(3), rot_l.flatten(3)], dim=-1) # [N, L, 4, 15]
        mot_gcn_r = torch.cat([acc_r.flatten(3), gyr_r.flatten(3), rot_r.flatten(3)], dim=-1) # [N, L, 4, 15]
        mot_l = torch.cat([acc_l.flatten(2), gyr_l.flatten(2), rot_l.flatten(2)], dim=-1) # [N, L, 4*15=60]
        mot_r = torch.cat([acc_r.flatten(2), gyr_r.flatten(2), rot_r.flatten(2)], dim=-1) # [N, L, 4*15=60]

        mot_gcn = torch.cat([acc.flatten(3), gyr.flatten(3), rot.flatten(3)], dim=-1) # [N, L, 7, 15]
        mot = torch.cat([acc.flatten(2), gyr.flatten(2), rot.flatten(2)], dim=-1) # [N, L, 7*15=105]

        mot_f_kam_l = self.motion_embed_kam_l(mot_l.permute(0, 2, 1)).permute(0, 2, 1) # [N, L, 32]
        mot_f_kam_r = self.motion_embed_kam_r(mot_r.permute(0, 2, 1)).permute(0, 2, 1) # [N, L, 32]
        mot_f_grf = self.motion_embed_grf(mot.permute(0, 2, 1)).permute(0, 2, 1) # [N, L, 32]
        mot_f_mass_mat = self.motion_embed_mass_mat(mot.permute(0, 2, 1)).permute(0, 2, 1) # [N, L, 32]
        mot_f_kaa_l = self.motion_embed_kaa_l(mot_l.permute(0, 2, 1)).permute(0, 2, 1) # [N, L, 32]
        mot_f_kaa_r = self.motion_embed_kaa_r(mot_r.permute(0, 2, 1)).permute(0, 2, 1) # [N, L, 32]

        bsp = bsp.unsqueeze(1).repeat(1, x.size(1), 1) # [N, L, 48]
        height = height.unsqueeze(1).unsqueeze(2).repeat(1, x.size(1), 12) # [N, L, 1]
        mass = mass.unsqueeze(1).unsqueeze(2).repeat(1, x.size(1), 12) # [N, L, 1]

        personal_info = torch.cat([bsp, height, mass], dim=-1) # [N, L, 45]
        personal_info_f = self.personal_encode(personal_info)
        personal_info_f_l = self.personal_encode_l(personal_info)
        personal_info_f_r = self.personal_encode_r(personal_info)
        # pose_l = self.pose_map_l(pose)
        # pose_r = self.pose_map_r(pose)

        base_grf = torch.cat([mot_f_grf, pose, personal_info_f], dim=-1) # [N, L, 16+32+24=64]
        base_mass_mat = torch.cat([mot_f_mass_mat, pose, personal_info_f], dim=-1) 
        base_kam_l = torch.cat([mot_f_kam_l, pose], dim=-1)
        base_kam_r = torch.cat([mot_f_kam_r, pose], dim=-1)
        base_kaa_l = torch.cat([mot_f_kaa_l, pose], dim=-1)
        base_kaa_r = torch.cat([mot_f_kaa_r, pose], dim=-1)

        # bir_time = time.time()

        grf_f, _ = self.grf_model(base_grf)
        grf_f = self.grf_encode(grf_f) # [N, L, 32]
        grf_out = self.grf_map(grf_f) # [N, L, 6]
        cop_out = self.cop_map(grf_f) # [N, L, 6]

        mass_mat_f, _ = self.mass_mat_model(base_mass_mat)
        mass_mat_f = self.mass_mat_encode(mass_mat_f) # [N, L, 32]
        mass_mat_out = self.mass_mat_map(mass_mat_f) # [N, L, 24 * 24]

        kaa_l_f, _ = self.kaa_l_model(base_kaa_l)
        kaa_r_f, _ = self.kaa_r_model(base_kaa_r)
        kaa_f_l = self.kaa_l_encode(kaa_l_f) # [N, L, 16]
        kaa_f_r = self.kaa_r_encode(kaa_r_f) # [N, L, 16]
        kaa_l_out = self.kaa_l_map(kaa_f_l) # [N, L, 1]
        kaa_r_out = self.kaa_r_map(kaa_f_r) # [N, L, 1]

        base_kam_l, _ = self.base_kam_model_l(base_kam_l)
        base_kam_r, _ = self.base_kam_model_r(base_kam_r)

        # 使用FiLM进行特征融合
        gamma_l, beta_l = torch.chunk(self.film_generator_l(torch.cat([personal_info_f_l, pose], dim=-1)), 2, dim=-1)
        base_kam_l_filmed = (1 + gamma_l) * base_kam_l + beta_l

        gamma_r, beta_r = torch.chunk(self.film_generator_r(torch.cat([personal_info_f_r, pose], dim=-1)), 2, dim=-1)
        base_kam_r_filmed = (1 + gamma_r) * base_kam_r + beta_r

        # FiLM融合
               
        kam_f_pred_l = torch.cat([base_kam_l_filmed, grf_f, mass_mat_f], dim=-1)
        kam_f_pred_r = torch.cat([base_kam_r_filmed, grf_f, mass_mat_f], dim=-1)

        # # Concatenate personal_info with features for attention query
        # kam_f_pred_l_with_personal = torch.cat([kam_f_pred_l, personal_info_f_l], dim=-1)
        # kam_f_pred_r_with_personal = torch.cat([kam_f_pred_r, personal_info_f_r], dim=-1)

        kam_f_pred_l_attn, _ = self.feature_attention_l(
            query=kam_f_pred_r,
            key=kam_f_pred_l,
            value=kam_f_pred_l
        )
        # kam_f_pred_l_self, _ = self.feature_attention_l_self(
        #     query=kam_f_pred_l,
        #     key=kam_f_pred_l,
        #     value=kam_f_pred_l,
        # )
        kam_f_pred_l = self.feature_norm_l(kam_f_pred_l + kam_f_pred_l_attn)
        
        kam_f_pred_r_attn, _ = self.feature_attention_r(
            query=kam_f_pred_l,
            key=kam_f_pred_r,
            value=kam_f_pred_r
        )

        # kam_f_pred_r_self, _ = self.feature_attention_r_self(
        #    query = kam_f_pred_r, 
        #    key = kam_f_pred_r, 
        #    value = kam_f_pred_r    
        # )


        kam_f_pred_r = self.feature_norm_r(kam_f_pred_r + kam_f_pred_r_attn)

        kam_l_value = torch.cat([m(kam_f_pred_l) for m in self.kam_l_model], dim=-1) # [N, L, 5]
        kam_r_value = torch.cat([m(kam_f_pred_r) for m in self.kam_r_model], dim=-1) # [N, L, 5]

        kam_l_switch_f = torch.cat([kaa_l_out, personal_info], dim=-1)
        kam_r_switch_f = torch.cat([kaa_r_out, personal_info], dim=-1)

        kam_l_switch = self.bsp_kam_l_switch(kam_l_switch_f)
        kam_r_switch = self.bsp_kam_r_switch(kam_r_switch_f)

        kam_l_out = torch.sum(kam_l_value * kam_l_switch, dim=-1, keepdim=True)
        kam_r_out = torch.sum(kam_r_value * kam_r_switch, dim=-1, keepdim=True)
        kam_out = torch.cat([kam_l_out, kam_r_out], dim=-1)
        kam_value = torch.cat([kam_l_value, kam_r_value], dim=-1)

        # end = time.time()
        # bir_period = bir_time - start
        # end_period = end - bir_time
        # print('Total Processed Time (ms) per 1s sample', (end-start) / (x.size(1)/200) * 1000)
        # print('Bir Processed Time (ms) per 1s sample', bir_period / (x.size(1)/200) * 1000)
        # print('End Processed Time (ms) per 1s sample', end_period / (x.size(1)/200) * 1000)


        return leaf_joint, full_joint, pose, None, (kam_out, kam_value), grf_out, cop_out, mass_mat_out, (kam_l_switch, kam_r_switch), (kaa_l_out, kaa_r_out)
    
    def configure_optimizers(self):
        # 创建两个参数组：一组用于ikf_model，另一组用于其他参数
        ikf_params = []
        other_params = []
        
        # 将参数分配到不同的组
        for name, param in self.named_parameters():
            if 'ikf_model' in name:
                ikf_params.append(param)
            else:
                other_params.append(param)
        
        # 为ikf_model创建单独的优化器，使用较小的学习率
        ikf_optimizer = torch.optim.AdamW(ikf_params, lr=config['lr'] * 0.5)  # 使用较小的学习率
        
        # 为其他参数创建优化器
        other_optimizer = torch.optim.AdamW(other_params, lr=config['lr'])
        
        # 创建学习率调度器
        # 使用余弦退火调度器，在50个epoch内逐渐降低学习率
        other_scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            other_optimizer, 
            T_max=80,  # 设置为总epoch数
            eta_min=config['lr'] * 0.01  # 最小学习率为初始学习率的1%
        )
        
        ikf_scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            ikf_optimizer, 
            T_max=80,  # 设置为总epoch数
            eta_min=(config['lr'] * 0.5) * 0.01  # 最小学习率为初始学习率的1%
        )
        
        # 返回优化器和调度器
        return [
            {"optimizer": other_optimizer, "lr_scheduler": other_scheduler},
            {"optimizer": ikf_optimizer, "lr_scheduler": ikf_scheduler}
        ]

        return [other_optimizer, ikf_optimizer]  # 返回两个优化器

        # optimizer = torch.optim.AdamW(self.parameters(), lr=config['lr'])

        # return [optimizer]
    
    def training_step(self, batch, batch_idx):

        acc, gyr, rot, att, ik, id_data = batch[0], batch[1], batch[2], batch[3], batch[4], batch[5]
        contact, l_flag, r_flag, measure = batch[6], batch[7], batch[8], batch[9]
        grf, cop, mass_mat, src_key_padding_masks = batch[10], batch[11], batch[12], batch[13]
        bsp, height, mass, trial_name, seq_len = batch[-5], batch[-4], batch[-3], batch[-2], batch[-1]

        kam_l = id_data[:, :, 0]
        kam_r = id_data[:, :, 1]
        measure_l = (measure[:, :, 0] == 1).bool()
        measure_r = (measure[:, :, 1] == 1).bool()
        kaa_l = ik[:, :, 16] / 20
        kaa_r = ik[:, :, 13] / 20
        kra_l = ik[:, :, 17] / 20
        kra_r = ik[:, :, 14] / 20

        x = normalize_and_concat(acc, rot)

        leaf_out, full_out, pose_out, contact_out, kam_out, grf_out, cop_out, mass_mat_out, kam_switch, kaa_out = self.forward(x, acc, gyr, rot, att, bsp, height, mass, seq_len, src_key_padding_masks)
        # kam_loss, kaa_loss = 0, 0
        kam_l_loss, kam_r_loss, kaa_r_loss, kaa_l_loss = 0, 0, 0, 0

        # for i in range(kam_l.shape[0]):
        #     if l_flag[i]:
        #         diff = (kam_out[0][i, :, 0] - kam_l[i, :]).abs()
        #         kam_l_loss += self.weighted_criterion(kam_out[0][i, :, 0], kam_l[i, :], kam_l[i, :].abs()).mean() + freq_loss(kam_out[0][i, :, 0], kam_l[i, :]) 
        #         kaa_l_loss += self.criterion(kaa_out[0][i, :, 0], kaa_l[i, :]).mean() 
        #         # + self.peak_loss(kam_out[0][i, :, 0], kam_l[i, :]) 
        #                 # + weighted_focal_mse_loss(kam_out[1][i, :, 0], kam_l[i, :]) \
        #                 # + peak_loss(kam_out[1][i, :, 1], kam_l[i, :]) \
        #                 # + weighted_focal_mse_loss(kam_out[1][i, :, 2], kam_l[i, :], beta=5, gamma=5).mean() \
        #                 # + F.mse_loss(kam_out[1][i, measure_l[i], 3].mean(), kam_l[i, measure_l[i]].mean())
        #     if r_flag[i]:
        #         diff = (kam_out[0][i, :, 1] - kam_r[i, :]).abs()
        #         kam_r_loss += self.weighted_criterion(kam_out[0][i, :, 1], kam_r[i, :], kam_r[i, :].abs()).mean() + freq_loss(kam_out[0][i, :, 1], kam_r[i, :])
        #         kaa_r_loss += self.criterion(kaa_out[1][i, :, 0], kaa_r[i, :]).mean()
        #             # + self.peak_loss(kam_out[0][i, :, 1], kam_r[i, :])
        #                 # + weighted_focal_mse_loss(kam_out[1][i, :, 3], kam_r[i, :]) \
        #                 # # + peak_loss(kam_out[1][i, :, 4], kam_r[i, :]) \
        #                 # + weighted_focal_mse_loss(kam_out[1][i, :, 5], kam_r[i, :], beta=5, gamma=5).mean() \
        #                 # + F.mse_loss(kam_out[1][i, measure_r[i], 7].mean(), kam_r[i, measure_r[i]].mean())

        for i in range(kam_l.shape[0]):
            if l_flag[i]:
                diff = (kam_out[0][i, :, 0] - kam_l[i, :]).abs()
                kam_l_loss += 5 * self.weighted_criterion(kam_out[0][i, :, 0], kam_l[i, :], kam_l[i, :].abs()).mean() + freq_loss(kam_out[0][i, :, 0], kam_l[i, :]) 
                kaa_l_loss += self.criterion(kaa_out[0][i, :, 0], kaa_l[i, :]).mean() 
        #                 + weighted_focal_mse_loss(kam_out[1][i, measure_l[i], 0], kam_l[i, measure_l[i]]) \
        #                 + peak_loss(kam_out[1][i, measure_l[i], 1], kam_l[i, measure_l[i]]) \
        #                 + weighted_focal_mse_loss(kam_out[1][i, measure_l[i], 2], kam_l[i, measure_l[i]], beta=5, gamma=5).mean() \
        #                 # + F.mse_loss(kam_out[1][i, measure_l[i], 3].mean(), kam_l[i, measure_l[i]].mean())
            if r_flag[i]:
                diff = (kam_out[0][i, :, 1] - kam_r[i, :]).abs()
                kam_r_loss += 5 * self.weighted_criterion(kam_out[0][i, :, 1], kam_r[i, :], kam_r[i, :].abs()).mean() + freq_loss(kam_out[0][i, :, 1], kam_r[i, :]) 
                kaa_r_loss += self.criterion(kaa_out[1][i, :, 0], kaa_r[i, :]).mean()
        #                 + weighted_focal_mse_loss(kam_out[1][i, measure_r[i], 3], kam_r[i, measure_r[i]]) \
        #                 + peak_loss(kam_out[1][i, measure_r[i], 4], kam_r[i, measure_r[i]]) \
        #                 + weighted_focal_mse_loss(kam_out[1][i, measure_r[i], 5], kam_r[i, measure_r[i]], beta=5, gamma=5).mean() \
        #                 # + F.mse_loss(kam_out[1][i, measure_r[i], 7].mean(), kam_r[i, measure_r[i]].mean())

        
        # total_kam_loss = kam_loss / (l_flag.sum() + r_flag.sum())
        total_kam_l_loss = kam_l_loss / (l_flag.sum())
        total_kam_r_loss = kam_r_loss / (r_flag.sum())
        total_kaa_l_loss = kaa_l_loss / (l_flag.sum())
        total_kaa_r_loss = kaa_r_loss / (r_flag.sum())

        # GRF, COP, Mass Matrix loss
        grf_loss = self.criterion(grf_out, grf).mean() 
        cop_loss = self.criterion(cop_out, cop).mean()
        mass_mat_loss = self.criterion(mass_mat_out, mass_mat).mean()


        def entropy_loss(x):
            x = torch.clamp(x, 1e-8, 1)
            return -torch.sum(x * torch.log(x)).mean()
        
        moe_loss = entropy_loss(kam_switch[0]) + entropy_loss(kam_switch[1])

        loss = 10 * total_kam_l_loss / total_kam_l_loss.item() + 10 * total_kam_r_loss / total_kam_r_loss.item() \
        + (grf_loss / grf_loss.item() + cop_loss / cop_loss.item() + mass_mat_loss / mass_mat_loss.item()) \
        + moe_loss / moe_loss.item() + 3 * total_kaa_l_loss / total_kaa_l_loss.item() + 3 * total_kaa_r_loss / total_kaa_r_loss.item()
                
        # 获取两个优化器
        other_optimizer, ikf_optimizer = self.optimizers()
        
        # 清除梯度
        other_optimizer.zero_grad()
        ikf_optimizer.zero_grad()
        
        # 反向传播
        self.manual_backward(loss)
        
        # 梯度裁剪
        self.clip_gradients(other_optimizer, gradient_clip_algorithm='norm')
        self.clip_gradients(ikf_optimizer, gradient_clip_algorithm='norm')
        
        # 更新参数
        other_optimizer.step()
        ikf_optimizer.step()

        return loss
                
        # self.optimizers().zero_grad()
        # self.manual_backward(loss)
        # self.clip_gradients(self.optimizers(), gradient_clip_algorithm='norm')
        # self.optimizers().step()

        return loss
    
    def validation_step(self, batch, batch_idx):
        acc, gyr, rot, att, ik, id_data = batch[0], batch[1], batch[2], batch[3], batch[4], batch[5]
        contact, l_flag, r_flag, measure = batch[6], batch[7], batch[8], batch[9]
        grf, cop, mass_mat, src_key_padding_masks = batch[10], batch[11], batch[12], batch[13]
        bsp, height, mass, trial_name, seq_len = batch[-5], batch[-4], batch[-3], batch[-2], batch[-1]

        kam_l = id_data[:, :, 0]
        kam_r = id_data[:, :, 1]
        measure_l = (measure[:, :, 0] == 1).bool()
        measure_r = (measure[:, :, 1] == 1).bool()
        
        x = normalize_and_concat(acc, rot)

        leaf_out, full_out, pose_out, contact_out, kam_out, grf_out, cop_out, mass_mat_out, kam_switch, kaa_out = self.forward(x, acc, gyr, rot, att, bsp, height, mass, seq_len, src_key_padding_masks)

        trial_name_l, trial_name_r = [], []
        kam_l_pred, kam_r_pred = [], []
        kam_l_true, kam_r_true = [], []
        
        kam_l = id_data[:, :, 0]
        kam_r = id_data[:, :, 1]
        measure_l = (measure[:, :, 0] == 1).bool()
        measure_r = (measure[:, :, 1] == 1).bool()
        kaa_l = ik[:, :, 16] / 20
        kaa_r = ik[:, :, 13] / 20

        # GRF, COP, Mass Matrix loss
        grf_loss = self.criterion(grf_out, grf).mean() 
        cop_loss = self.criterion(cop_out, cop).mean()
        mass_mat_loss = self.criterion(mass_mat_out, mass_mat).mean()

        kam_l_loss, kam_r_loss, kaa_r_loss, kaa_l_loss = 0, 0, 0, 0
        for i in range(kam_l.shape[0]):
            if l_flag[i]:
                kam_l_loss += 5 * self.weighted_criterion(kam_out[0][i, :, 0], kam_l[i, :], kam_l[i, :].abs()).mean() + freq_loss(kam_out[0][i, :, 0], kam_l[i, :]) 
                kaa_l_loss += self.criterion(kaa_out[0][i, :, 0], kaa_l[i, :]).mean() 

            if r_flag[i]:
                kam_r_loss += 5 * self.weighted_criterion(kam_out[0][i, :, 1], kam_r[i, :], kam_r[i, :].abs()).mean() + freq_loss(kam_out[0][i, :, 1], kam_r[i, :]) 
                kaa_r_loss += self.criterion(kaa_out[1][i, :, 0], kaa_r[i, :]).mean()

        
        # total_kam_loss = kam_loss / (l_flag.sum() + r_flag.sum())
        total_kam_l_loss = kam_l_loss / (l_flag.sum())
        total_kam_r_loss = kam_r_loss / (r_flag.sum())
        total_kaa_l_loss = kaa_l_loss / (l_flag.sum())
        total_kaa_r_loss = kaa_r_loss / (r_flag.sum())

        for i, f in enumerate(l_flag):
            if f:
                trial_name_l.append(trial_name[i])
                # Create mask and fill 0s
                # mask = measure[i, :, 0].long() == 1
                # pred_data = torch.zeros_like(kam_out[0][i, :, 0])
                # true_data = torch.zeros_like(kam_l[i, :])
                # pred_data[mask] = kam_out[0][i, mask, 0]
                # true_data[mask] = kam_l[i, mask]
                # kam_l_pred.append(pred_data.detach().cpu())
                # kam_l_true.append(true_data.detach().cpu())
                kam_l_pred.append(kam_out[0][i, measure_l[i], 0].detach().cpu())
                kam_l_true.append(kam_l[i, measure_l[i]].detach().cpu())
                # kam_l_pred.append(kam_out[0][i, :, 0].detach().cpu())
                # kam_l_true.append(kam_l[i, :].detach().cpu())

        for i, f in enumerate(r_flag):
            if f:
                trial_name_r.append(trial_name[i])
                # Create mask and fill 0s
                # mask = measure[i, :, 1].long() == 1
                # pred_data = torch.zeros_like(kam_out[0][i, :, 1])
                # true_data = torch.zeros_like(kam_r[i, :])
                # pred_data[mask] = kam_out[0][i, mask, 1]
                # true_data[mask] = kam_r[i, mask]
                # kam_r_pred.append(pred_data.detach().cpu())
                # kam_r_true.append(true_data.detach().cpu())
                kam_r_pred.append(kam_out[0][i, measure_r[i], 1].detach().cpu())
                kam_r_true.append(kam_r[i, measure_r[i]].detach().cpu())
                # kam_r_pred.append(kam_out[0][i, :, 1].detach().cpu())
                # kam_r_true.append(kam_r[i, :].detach().cpu())

        self.validation_step_outputs.append({
            'kam_l_pred': kam_l_pred,
            'kam_r_pred': kam_r_pred,
            'kam_l_true': kam_l_true,
            'kam_r_true': kam_r_true,
            'trial_name_l': trial_name_l,
            'trial_name_r': trial_name_r,
            'grf_loss': grf_loss.item(),
            'cop_loss': cop_loss.item(),
            'mass_mat_loss': mass_mat_loss.item(),
            'kaa_l_loss': total_kaa_l_loss.item(),
            'kaa_r_loss': total_kaa_r_loss.item(),
        })

        return None
    

    def test_step(self, batch, batch_idx):
        acc, gyr, rot, att, ik, id_data = batch[0], batch[1], batch[2], batch[3], batch[4], batch[5]
        contact, l_flag, r_flag, measure = batch[6], batch[7], batch[8], batch[9]
        grf, cop, mass_mat, src_key_padding_masks = batch[10], batch[11], batch[12], batch[13]
        bsp, height, mass, trial_name, seq_len = batch[-5], batch[-4], batch[-3], batch[-2], batch[-1]

        kam_l = id_data[:, :, 0]
        kam_r = id_data[:, :, 1]
        measure_l = (measure[:, :, 0] == 1).bool()
        measure_r = (measure[:, :, 1] == 1).bool()
        kaa_l = ik[:, :, 16] / 20
        kaa_r = ik[:, :, 13] / 20
        kra_l = ik[:, :, 17] / 20
        kra_r = ik[:, :, 14] / 20

        measure_l = (measure[:, :, 0] == 1).bool()
        measure_r = (measure[:, :, 1] == 1).bool()

        x = normalize_and_concat(acc, rot)

        leaf_out, full_out, pose_out, contact_out, kam_out, grf_out, cop_out, mass_mat_out, kam_switch, kaa_out = self.forward(x, acc, gyr, rot, att, bsp, height, mass, seq_len, src_key_padding_masks)

        trial_name_l, trial_name_r = [], []
        kam_l_pred, kam_r_pred = [], []
        kam_l_true, kam_r_true = [], []
        grf_l_true, grf_r_true = [], []
        grf_l_pred, grf_r_pred = [], []
        cop_l_true, cop_r_true = [], []
        cop_l_pred, cop_r_pred = [], []
        mass_mat_true, mass_mat_pred = [], []

        for i, f in enumerate(l_flag):
            mass_mat_true.append(mass_mat[i, :, :].detach().cpu())
            mass_mat_pred.append(mass_mat_out[i, :, :].detach().cpu())
            if f:
                trial_name_l.append(trial_name[i])
                kam_l_pred.append(kam_out[0][i, measure[i, :, 0].long()==1, 0].detach().cpu())
                kam_l_true.append(kam_l[i, measure[i, :, 0].long()==1].detach().cpu())
                grf_l_pred.append(grf_out[i, measure_l[i], :3].detach().cpu())
                grf_l_true.append(grf[i, measure_l[i], :3].detach().cpu())
                cop_l_pred.append(cop_out[i, measure_l[i], :3].detach().cpu())
                cop_l_true.append(cop[i, measure_l[i], :3].detach().cpu())

        for i, f in enumerate(r_flag):
            if f:
                trial_name_r.append(trial_name[i])
                kam_r_pred.append(kam_out[0][i, measure[i, :, 1].long()==1, 1].detach().cpu())
                kam_r_true.append(kam_r[i, measure[i, :, 1].long()==1].detach().cpu())
                grf_r_pred.append(grf_out[i, measure_r[i], 3:].detach().cpu())
                grf_r_true.append(grf[i, measure_r[i], 3:].detach().cpu())
                cop_r_pred.append(cop_out[i, measure_r[i], 3:].detach().cpu())
                cop_r_true.append(cop[i, measure_r[i], 3:].detach().cpu())

        self.test_step_outputs.append({
            'kam_l_pred': kam_l_pred,
            'kam_r_pred': kam_r_pred,
            'kam_l_true': kam_l_true,
            'kam_r_true': kam_r_true,
            'trial_name_l': trial_name_l,
            'trial_name_r': trial_name_r,
            'mass_mat_true': mass_mat_true,
            'mass_mat_pred': mass_mat_pred,
            'grf_l_pred': grf_l_pred,
            'grf_r_pred': grf_r_pred,
            'cop_l_pred': cop_l_pred,
            'cop_r_pred': cop_r_pred,
            'grf_l_true': grf_l_true,
            'grf_r_true': grf_r_true,
            'cop_l_true': cop_l_true,
            'cop_r_true': cop_r_true,
        })

        return None
    
   
    def epoch_end(self, outputs, prefix):
        kam_l_out = [sub_tensor for o in outputs for sub_tensor in o['kam_l_pred']]
        kam_r_out = [sub_tensor for o in outputs for sub_tensor in o['kam_r_pred']]
        kam_l_true = [sub_tensor for o in outputs for sub_tensor in o['kam_l_true']]
        kam_r_true = [sub_tensor for o in outputs for sub_tensor in o['kam_r_true']]


        self.log(f'{prefix}_kam_l_RMSE (Nm/kg)', torch.stack([self.rmse(kam_l_out[i], kam_l_true[i], squared=False) for i in range(len(kam_l_out))], dim=0).mean(), on_step=False, on_epoch=True,logger=True, sync_dist=True)
        self.log(f'{prefix}_kam_l_NRMSE_per_trial', torch.stack([self.rmse(kam_l_out[i], kam_l_true[i], squared=False) / torch.max(torch.abs(kam_l_true[i])) for i in range(len(kam_l_out))], dim=0).mean(), on_step=False, on_epoch=True,logger=True, sync_dist=True)
        
        self.log(f'{prefix}_kam_r_RMSE (Nm/kg)', torch.stack([self.rmse(kam_r_out[i], kam_r_true[i], squared=False) for i in range(len(kam_r_out))], dim=0).mean(), on_step=False, on_epoch=True,logger=True, sync_dist=True)
        self.log(f'{prefix}_kam_r_NRMSE_per_trial', torch.stack([self.rmse(kam_r_out[i], kam_r_true[i], squared=False) / torch.max(torch.abs(kam_r_true[i])) for i in range(len(kam_r_out))], dim=0).mean(), on_step=False, on_epoch=True,logger=True, sync_dist=True)

        if prefix == 'val':
            self.log(f'{prefix}_kam_l_R2', torch.stack([self.r2_l(kam_l_out[i], kam_l_true[i]) for i in range(len(kam_l_out))], dim=0).mean(), on_step=False, on_epoch=True,logger=True, sync_dist=True)
            self.log(f'{prefix}_kam_r_R2', torch.stack([self.r2_r(kam_r_out[i], kam_r_true[i]) for i in range(len(kam_r_out))], dim=0).mean(), on_step=False, on_epoch=True,logger=True, sync_dist=True)
            self.log(f'{prefix}_kam_l_R', torch.stack([self.r_l(kam_l_out[i], kam_l_true[i]) for i in range(len(kam_l_out))], dim=0).mean(), on_step=False, on_epoch=True,logger=True, sync_dist=True)
            self.log(f'{prefix}_kam_r_R', torch.stack([self.r_r(kam_r_out[i], kam_r_true[i]) for i in range(len(kam_r_out))], dim=0).mean(), on_step=False, on_epoch=True,logger=True, sync_dist=True)

            subj_kam_l_max = max([torch.max(torch.abs(kam_l_true[i])) for i in range(len(kam_l_out))])
            subj_kam_r_max = max([torch.max(torch.abs(kam_r_true[i])) for i in range(len(kam_r_out))])

            subj_kam_l_range = max([torch.max(kam_l_true[i]) for i in range(len(kam_l_out))]) - min(torch.min(kam_l_true[i]) for i in range(len(kam_l_out)))
            subj_kam_r_range = max([torch.max(kam_r_true[i]) for i in range(len(kam_r_out))]) - min(torch.min(kam_r_true[i]) for i in range(len(kam_r_out)))

            subj_kam_max = max(subj_kam_l_max, subj_kam_r_max)
            subj_kam_range = max(subj_kam_l_range, subj_kam_r_range)

            self.log(f'{prefix}_kam_l_NRMSE_pre_subj', torch.stack([self.rmse(kam_l_out[i], kam_l_true[i], squared=False) / subj_kam_l_max for i in range(len(kam_l_out))], dim=0).mean(), on_step=False, on_epoch=True,logger=True, sync_dist=True)
            self.log(f'{prefix}_kam_r_NRMSE_pre_subj', torch.stack([self.rmse(kam_r_out[i], kam_r_true[i], squared=False) / subj_kam_r_max for i in range(len(kam_r_out))], dim=0).mean(), on_step=False, on_epoch=True,logger=True, sync_dist=True)
            self.log(f'{prefix}_kam_l_NRMSE_pre_subj_allmax', torch.stack([self.rmse(kam_l_out[i], kam_l_true[i], squared=False) / subj_kam_max for i in range(len(kam_l_out))], dim=0).mean(), on_step=False, on_epoch=True,logger=True, sync_dist=True)
            self.log(f'{prefix}_kam_r_NRMSE_pre_subj_allmax', torch.stack([self.rmse(kam_r_out[i], kam_r_true[i], squared=False) / subj_kam_max for i in range(len(kam_r_out))], dim=0).mean(), on_step=False, on_epoch=True,logger=True, sync_dist=True)

            self.log(f'{prefix}_kam_l_NRMSE_pre_subj_range', torch.stack([self.rmse(kam_l_out[i], kam_l_true[i], squared=False) / subj_kam_l_range for i in range(len(kam_l_out))], dim=0).mean(), on_step=False, on_epoch=True,logger=True, sync_dist=True)
            self.log(f'{prefix}_kam_r_NRMSE_pre_subj_range', torch.stack([self.rmse(kam_r_out[i], kam_r_true[i], squared=False) / subj_kam_r_range for i in range(len(kam_r_out))], dim=0).mean(), on_step=False, on_epoch=True,logger=True, sync_dist=True)
            self.log(f'{prefix}_kam_l_NRMSE_pre_subj_allrange', torch.stack([self.rmse(kam_l_out[i], kam_l_true[i], squared=False) / subj_kam_range for i in range(len(kam_l_out))], dim=0).mean(), on_step=False, on_epoch=True,logger=True, sync_dist=True)
            self.log(f'{prefix}_kam_r_NRMSE_pre_subj_allrange', torch.stack([self.rmse(kam_r_out[i], kam_r_true[i], squared=False) / subj_kam_range for i in range(len(kam_r_out))], dim=0).mean(), on_step=False, on_epoch=True,logger=True, sync_dist=True)

            grf_loss = np.mean([x['grf_loss'] for x in self.validation_step_outputs])
            cop_loss = np.mean([x['cop_loss'] for x in self.validation_step_outputs])
            mass_mat_loss = np.mean([x['mass_mat_loss'] for x in self.validation_step_outputs])
            kaa_l_loss = np.mean([x['kaa_l_loss'] for x in self.validation_step_outputs])
            kaa_r_loss = np.mean([x['kaa_r_loss'] for x in self.validation_step_outputs])

            self.log('val_grf_loss', grf_loss, on_step=False, on_epoch=True,logger=True, sync_dist=True)
            self.log('val_cop_loss', cop_loss, on_step=False, on_epoch=True,logger=True, sync_dist=True)
            self.log('val_mass_mat_loss', mass_mat_loss, on_step=False, on_epoch=True,logger=True, sync_dist=True)
            self.log('val_kaa_l_loss', kaa_l_loss, on_step=False, on_epoch=True,logger=True, sync_dist=True)
            self.log('val_kaa_r_loss', kaa_r_loss, on_step=False, on_epoch=True,logger=True, sync_dist=True)

            trial_name_l_list = [(sub_tensor.split('/')[0], sub_tensor) for o in outputs for sub_tensor in o['trial_name_l']]
            trial_name_r_list = [(sub_tensor.split('/')[0], sub_tensor) for o in outputs for sub_tensor in o['trial_name_r']]
            trial_dict_l = {}
            trial_dict_r = {}

            for i, (subj_name, trial_name) in enumerate(trial_name_l_list):
                if subj_name not in trial_dict_l:
                    trial_dict_l[subj_name] = []
                trial_dict_l[subj_name].append(i)

            for i, (subj_name, trial_name) in enumerate(trial_name_r_list):
                if subj_name not in trial_dict_r:
                    trial_dict_r[subj_name] = []
                trial_dict_r[subj_name].append(i)

            if self.current_epoch % config['fig_save_freq'] == 1:
                for subj in config['subj_list']:
                    if subj in trial_dict_l.keys():
                        n_row = int(np.sqrt(len(trial_dict_l[subj]))) + 1
                        n_col = int(np.ceil(len(trial_dict_l[subj]) / n_row)) + 1
                        fig, ax = plt.subplots(n_row, n_col, figsize=(15, 15), sharex=True, tight_layout=True)
                        for i, j in enumerate(trial_dict_l[subj]):
                            ax[i // n_col, i % n_col].plot(kam_l_out[j].cpu().detach().numpy(), label='kam_l_pred', color='blue')
                            ax[i // n_col, i % n_col].plot(kam_l_true[j].cpu().detach().numpy(), label='kam_l_true', color='orange')
                            ax[i // n_col, i % n_col].set_title(trial_name_l_list[j])
                            # add R value for each plot
                            r = self.r_l(kam_l_out[j], kam_l_true[j])
                            r2 = self.r2_l(kam_l_out[j], kam_l_true[j])
                            rmse = self.rmse(kam_l_out[j], kam_l_true[j], squared=False)
                            ax[i // n_col, i % n_col].text(0.5, 0.6, f'R2={r2.item():.3f}', horizontalalignment='center', verticalalignment='center', transform=ax[i // n_col, i % n_col].transAxes)
                            ax[i // n_col, i % n_col].text(0.5, 0.5, f'R={r.item():.3f}', horizontalalignment='center', verticalalignment='center', transform=ax[i // n_col, i % n_col].transAxes)
                            ax[i // n_col, i % n_col].text(0.5, 0.4, f'RMSE={rmse.item():.3f}', horizontalalignment='center', verticalalignment='center', transform=ax[i // n_col, i % n_col].transAxes)

                        plt.savefig(self.fig_save_path + f'{prefix}_kam_l_{subj}_epoch={self.current_epoch}.png')
                        plt.close(fig)

                    if subj in trial_dict_r.keys():
                        n_row = int(np.sqrt(len(trial_dict_r[subj])) + 1)
                        n_col = int(np.ceil(len(trial_dict_r[subj]) / n_row)) + 1
                        fig, ax = plt.subplots(n_row, n_col, figsize=(15, 15), sharex=True, tight_layout=True)
                        for i, j in enumerate(trial_dict_r[subj]):
                            ax[i // n_col, i % n_col].plot(kam_r_out[j].cpu().detach().numpy(), label='kam_r_pred', color='blue')
                            ax[i // n_col, i % n_col].plot(kam_r_true[j].cpu().detach().numpy(), label='kam_r_true', color='orange')
                            ax[i // n_col, i % n_col].set_title(trial_name_r_list[j])
                            # add R value for each plot
                            r = self.r_r(kam_r_out[j], kam_r_true[j])
                            r2 = self.r2_r(kam_r_out[j], kam_r_true[j])
                            rmse = self.rmse(kam_r_out[j], kam_r_true[j], squared=False)
                            ax[i // n_col, i % n_col].text(0.5, 0.6, f'R2={r2.item():.3f}', horizontalalignment='center', verticalalignment='center', transform=ax[i // n_col, i % n_col].transAxes)
                            ax[i // n_col, i % n_col].text(0.5, 0.5, f'R={r.item():.3f}', horizontalalignment='center', verticalalignment='center', transform=ax[i // n_col, i % n_col].transAxes)
                            ax[i // n_col, i % n_col].text(0.5, 0.4, f'RMSE={rmse.item():.3f}', horizontalalignment='center', verticalalignment='center', transform=ax[i // n_col, i % n_col].transAxes)
                        plt.savefig(self.fig_save_path + f'{prefix}_kam_r_{subj}_epoch={self.current_epoch}.png')
                        plt.close(fig)
                    

    def on_train_epoch_end(self):
        schedulers = self.lr_schedulers()
        # schedulers.step()
        for scheduler in schedulers:
            scheduler.step()
        # pass

    def on_validation_epoch_end(self):
        self.epoch_end(self.validation_step_outputs, 'val')
        self.validation_step_outputs.clear()

    def on_test_epoch_end(self):
        # pass
        outputs = self.test_step_outputs
        with h5py.File(config['inference_save_file'], 'a') as f:
            kam_l_out = [sub_tensor.detach().cpu().numpy() for o in outputs for sub_tensor in o['kam_l_pred']]
            kam_r_out = [sub_tensor.detach().cpu().numpy() for o in outputs for sub_tensor in o['kam_r_pred']]
            kam_l_true = [sub_tensor.detach().cpu().numpy() for o in outputs for sub_tensor in o['kam_l_true']]
            kam_r_true = [sub_tensor.detach().cpu().numpy() for o in outputs for sub_tensor in o['kam_r_true']]
            trial_name_l_list = [sub_tensor for o in outputs for sub_tensor in o['trial_name_l']]
            trial_name_r_list = [sub_tensor for o in outputs for sub_tensor in o['trial_name_r']]
            grf_l_pred = [sub_tensor.detach().cpu().numpy() for o in outputs for sub_tensor in o['grf_l_pred']]
            grf_r_pred = [sub_tensor.detach().cpu().numpy() for o in outputs for sub_tensor in o['grf_r_pred']]
            cop_l_pred = [sub_tensor.detach().cpu().numpy() for o in outputs for sub_tensor in o['cop_l_pred']]
            cop_r_pred = [sub_tensor.detach().cpu().numpy() for o in outputs for sub_tensor in o['cop_r_pred']]
            grf_l_true = [sub_tensor.detach().cpu().numpy() for o in outputs for sub_tensor in o['grf_l_true']]
            grf_r_true = [sub_tensor.detach().cpu().numpy() for o in outputs for sub_tensor in o['grf_r_true']]
            cop_l_true = [sub_tensor.detach().cpu().numpy() for o in outputs for sub_tensor in o['cop_l_true']]
            cop_r_true = [sub_tensor.detach().cpu().numpy() for o in outputs for sub_tensor in o['cop_r_true']]
            mass_mat_pred = [sub_tensor.detach().cpu().numpy() for o in outputs for sub_tensor in o['mass_mat_pred']]
            mass_mat_true = [sub_tensor.detach().cpu().numpy() for o in outputs for sub_tensor in o['mass_mat_true']]

            # for i, trial_name in enumerate(trial_name_l_list):
            #     subj, task, num, _ = trial_name.split('/')
            #     if task == 'DJ' and f'{subj}/DJL/{num}' not in f:
            #         print('save', f'{subj}/DJL/{num}/')
            #         f.create_dataset(f'{subj}/DJL/{num}/kam_pred', data=kam_l_out[i])
            #         f.create_dataset(f'{subj}/DJL/{num}/kam_true', data=kam_l_true[i])
            #         f.create_dataset(f'{subj}/DJL/{num}/grf_pred', data=grf_l_pred[i])
            #         f.create_dataset(f'{subj}/DJL/{num}/grf_true', data=grf_l_true[i])
            #         f.create_dataset(f'{subj}/DJL/{num}/cop_pred', data=cop_l_pred[i])
            #         f.create_dataset(f'{subj}/DJL/{num}/cop_true', data=cop_l_true[i])
            #         f.create_dataset(f'{subj}/DJL/{num}/mass_mat_pred', data=mass_mat_pred[i])
            #         f.create_dataset(f'{subj}/DJL/{num}/mass_mat_true', data=mass_mat_true[i])
            #     elif trial_name not in f:
            #         print('save', trial_name)
            #         f.create_dataset(f'{trial_name}kam_pred', data=kam_l_out[i])
            #         f.create_dataset(f'{trial_name}kam_true', data=kam_l_true[i])
            #         f.create_dataset(f'{trial_name}grf_pred', data=grf_l_pred[i])
            #         f.create_dataset(f'{trial_name}grf_true', data=grf_l_true[i])
            #         f.create_dataset(f'{trial_name}cop_pred', data=cop_l_pred[i])
            #         f.create_dataset(f'{trial_name}cop_true', data=cop_l_true[i])
            #         f.create_dataset(f'{trial_name}mass_mat_pred', data=mass_mat_pred[i])
            #         f.create_dataset(f'{trial_name}mass_mat_true', data=mass_mat_true[i])
            #     else:
            #         print(f'{trial_name} already exists in the file')
            
            # for i, trial_name in enumerate(trial_name_r_list):
            #     subj, task, num, _ = trial_name.split('/')
            #     if task == 'DJ' and f'{subj}/DJR/{num}' not in f:
            #         print('save', f'{subj}/DJR/{num}/')
            #         f.create_dataset(f'{subj}/DJR/{num}/kam_pred', data=kam_r_out[i])
            #         f.create_dataset(f'{subj}/DJR/{num}/kam_true', data=kam_r_true[i])
            #         f.create_dataset(f'{subj}/DJR/{num}/grf_pred', data=grf_r_pred[i])
            #         f.create_dataset(f'{subj}/DJR/{num}/grf_true', data=grf_r_true[i])
            #         f.create_dataset(f'{subj}/DJR/{num}/cop_pred', data=cop_r_pred[i])
            #         f.create_dataset(f'{subj}/DJR/{num}/cop_true', data=cop_r_true[i])
            #         f.create_dataset(f'{subj}/DJR/{num}/mass_mat_pred', data=mass_mat_pred[i])
            #         f.create_dataset(f'{subj}/DJR/{num}/mass_mat_true', data=mass_mat_true[i])

            #     elif trial_name not in f:
            #         print('save', trial_name)
            #         f.create_dataset(f'{trial_name}kam_pred', data=kam_r_out[i])
            #         f.create_dataset(f'{trial_name}kam_true', data=kam_r_true[i])
            #         f.create_dataset(f'{trial_name}grf_pred', data=grf_r_pred[i])
            #         f.create_dataset(f'{trial_name}grf_true', data=grf_r_true[i])
            #         f.create_dataset(f'{trial_name}cop_pred', data=cop_r_pred[i])
            #         f.create_dataset(f'{trial_name}cop_true', data=cop_r_true[i])
            #         f.create_dataset(f'{trial_name}mass_mat_pred', data=mass_mat_pred[i])
            #         f.create_dataset(f'{trial_name}mass_mat_true', data=mass_mat_true[i])

            #     else:
            #         print(f'{trial_name} already exists in the file')

            for i, trial_name in enumerate(trial_name_l_list):
                subj, task, num, _ = trial_name.split('/')
                if task == 'DJ' and f'{subj}/DJL/{num}/{self.param}' not in f:
                    print('save', f'{subj}/DJL/{num}/{self.param}/')
                    f.create_dataset(f'{subj}/DJL/{num}/{self.param}/kam_pred', data=kam_l_out[i])
                    f.create_dataset(f'{subj}/DJL/{num}/{self.param}/kam_true', data=kam_l_true[i])
                    f.create_dataset(f'{subj}/DJL/{num}/{self.param}/grf_pred', data=grf_l_pred[i])
                    f.create_dataset(f'{subj}/DJL/{num}/{self.param}/grf_true', data=grf_l_true[i])
                    f.create_dataset(f'{subj}/DJL/{num}/{self.param}/cop_pred', data=cop_l_pred[i])
                    f.create_dataset(f'{subj}/DJL/{num}/{self.param}/cop_true', data=cop_l_true[i])
                    f.create_dataset(f'{subj}/DJL/{num}/{self.param}/mass_mat_pred', data=mass_mat_pred[i])
                    f.create_dataset(f'{subj}/DJL/{num}/{self.param}/mass_mat_true', data=mass_mat_true[i])
                elif f"{trial_name}{self.param}/" not in f:
                    print('save', f"{trial_name}{self.param}/")
                    f.create_dataset(f'{trial_name}{self.param}/kam_pred', data=kam_l_out[i])
                    f.create_dataset(f'{trial_name}{self.param}/kam_true', data=kam_l_true[i])
                    f.create_dataset(f'{trial_name}{self.param}/grf_pred', data=grf_l_pred[i])
                    f.create_dataset(f'{trial_name}{self.param}/grf_true', data=grf_l_true[i])
                    f.create_dataset(f'{trial_name}{self.param}/cop_pred', data=cop_l_pred[i])
                    f.create_dataset(f'{trial_name}{self.param}/cop_true', data=cop_l_true[i])
                    f.create_dataset(f'{trial_name}{self.param}/mass_mat_pred', data=mass_mat_pred[i])
                    f.create_dataset(f'{trial_name}{self.param}/mass_mat_true', data=mass_mat_true[i])
                else:
                    print(f'{trial_name} already exists in the file')
            
            for i, trial_name in enumerate(trial_name_r_list):
                subj, task, num, _ = trial_name.split('/')
                if task == 'DJ' and f'{subj}/DJR/{num}/{self.param}/' not in f:
                    print('save', f'{subj}/DJR/{num}/{self.param}/')
                    f.create_dataset(f'{subj}/DJR/{num}/{self.param}/kam_pred', data=kam_r_out[i])
                    f.create_dataset(f'{subj}/DJR/{num}/{self.param}/kam_true', data=kam_r_true[i])
                    f.create_dataset(f'{subj}/DJR/{num}/{self.param}/grf_pred', data=grf_r_pred[i])
                    f.create_dataset(f'{subj}/DJR/{num}/{self.param}/grf_true', data=grf_r_true[i])
                    f.create_dataset(f'{subj}/DJR/{num}/{self.param}/cop_pred', data=cop_r_pred[i])
                    f.create_dataset(f'{subj}/DJR/{num}/{self.param}/cop_true', data=cop_r_true[i])
                    f.create_dataset(f'{subj}/DJR/{num}/{self.param}/mass_mat_pred', data=mass_mat_pred[i])
                    f.create_dataset(f'{subj}/DJR/{num}/{self.param}/mass_mat_true', data=mass_mat_true[i])

                elif f"{trial_name}{self.param}/" not in f:
                    print('save', f"{trial_name}{self.param}/")
                    f.create_dataset(f'{trial_name}{self.param}/kam_pred', data=kam_r_out[i])
                    f.create_dataset(f'{trial_name}{self.param}/kam_true', data=kam_r_true[i])
                    f.create_dataset(f'{trial_name}{self.param}/grf_pred', data=grf_r_pred[i])
                    f.create_dataset(f'{trial_name}{self.param}/grf_true', data=grf_r_true[i])
                    f.create_dataset(f'{trial_name}{self.param}/cop_pred', data=cop_r_pred[i])
                    f.create_dataset(f'{trial_name}{self.param}/cop_true', data=cop_r_true[i])
                    f.create_dataset(f'{trial_name}{self.param}/mass_mat_pred', data=mass_mat_pred[i])
                    f.create_dataset(f'{trial_name}{self.param}/mass_mat_true', data=mass_mat_true[i])

                else:
                    print(f'{trial_name} already exists in the file')

        self.test_step_outputs.clear()

    def on_load_checkpoint(self, checkpoint):
        return super().on_load_checkpoint(checkpoint)


    def init_weight(self):

        # initialize all Linear inside all submodules like ModuleList and Sequential
        def init_weights(m):
            if type(m) == nn.Linear and type(m) is not IKModule and type(m) is not IKFModule:
                torch.nn.init.xavier_uniform_(m.weight)
                # m.bias.data.fill_(0.01)

        self.apply(init_weights)

