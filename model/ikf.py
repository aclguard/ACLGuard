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
# from torchmetrics.functional import pearson_corrcoef as PCC
from torchmetrics.functional import mean_squared_error as mse_fn
from ml.model.ik import IKModule
from ml.model.ode import *
import math
from torch.nn.modules.loss import _Loss
from rotary_embedding_torch import RotaryEmbedding

class IKFModule(pl.LightningModule):
    def __init__(self, ckpt_path, subj):
        super().__init__()
        self.ik_module = IKModule.load_from_checkpoint(ckpt_path)
        self.criterion = nn.MSELoss()
        self.subj = subj
        self.criterion_contact = nn.BCEWithLogitsLoss()

        self.contact_model = RNNWithInit(input_size=84 + 8 * 3,
                        rnn_type='gru',
                        bidirectional=True,
                        init_size = 43,
                        output_size=2,
                        hidden_size=32,
                        num_rnn_layer=1,
                        dropout=0.5)
        
        self.sigmoid = nn.Sigmoid()
        self.init_weight()

        self.automatic_optimization = False
        self.subj = subj

    def init_weight(self):

        # initialize all Linear inside all submodules like ModuleList and Sequential
        def init_weights(m):
            if type(m) == nn.Linear and type(m) is not IKModule:
                torch.nn.init.xavier_uniform_(m.weight)
                # m.bias.data.fill_(0.01)

        self.apply(init_weights)

    def forward(self, x, acc, gyr, rot, bsp, seq_len):
        leaf_joint, full_joint, pose = self.ik_module(x, seq_len)
        contact, contact_h = self.contact_model((torch.cat([pose, x], dim=-1), bsp), seq_len)
        return leaf_joint, full_joint, pose, contact
    
    def configure_optimizers(self):
        optimizer = torch.optim.Adam(self.parameters(), lr=config['ik_lr'])
        scheduler = torch.optim.lr_scheduler.CosineAnnealingWarmRestarts(optimizer, T_0=10, T_mult=2, eta_min=1e-4)
        return [optimizer], [scheduler]

    def training_step(self, batch, batch_idx):
        acc, gyr, rot, ik, id_data = batch[0], batch[1], batch[2], batch[4], batch[5]
        contact, l_flag, r_flag, measure = batch[6], batch[7], batch[8], batch[9]
        grf, cop, mass_mat, src_key_padding_masks = batch[10], batch[11], batch[12], batch[13]
        bsp, height, mass, trial_name, seq_len = batch[-5], batch[-4], batch[-3], batch[-2], batch[-1]

        x = normalize_and_concat(acc, rot)
        leaf_out, full_out, ik_out, contact_out = self.forward(x, acc, gyr, rot, bsp, seq_len)

        # IK loss
        leaf_loss = self.criterion(leaf_out, ik[:, :, leaf_idx]).mean()
        full_loss = self.criterion(full_out, ik[:, :, full_idx]).mean()
        ik_loss = self.criterion(ik_out, ik).mean() + leaf_loss + full_loss   

        # contact loss
        contact_loss = self.criterion_contact(contact_out[:, :, 0], measure[:, :, 0]) + self.criterion_contact(contact_out[:, :, 1], measure[:, :, 1]) 

        loss = ik_loss/ik_loss.item() + contact_loss/contact_loss.item()  

        self.log('train_ik_loss', ik_loss, on_step=False, on_epoch=True, prog_bar=True, logger=True, sync_dist=True, batch_size=config['train_batch_size'])

        # [o.zero_grad() for o in self.optimizers()]
        self.optimizers().zero_grad()
        self.manual_backward(loss)
        self.clip_gradients(self.optimizers(), gradient_clip_algorithm='norm')
        self.optimizers().step()


    def validation_step(self, batch, batch_idx):
        acc, gyr, rot, ik, id_data = batch[0], batch[1], batch[2], batch[4], batch[5]
        contact, l_flag, r_flag, measure = batch[6], batch[7], batch[8], batch[9]
        grf, cop, mass_mat, src_key_padding_masks = batch[10], batch[11], batch[12], batch[13]
        bsp, height, mass, trial_name, seq_len = batch[-5], batch[-4], batch[-3], batch[-2], batch[-1]

        kam_l = id_data[:, :, 0]
        kam_r = id_data[:, :, 1]

        x = normalize_and_concat(acc, rot)
        leaf_out, full_out, pose_out, contact_out = self.forward(x, acc, gyr, rot, bsp, seq_len)

        ik_loss = self.criterion(pose_out, ik).mean()

        self.log('val_ik_loss', ik_loss, on_step=False, on_epoch=True, prog_bar=True, logger=True, sync_dist=True, batch_size=config['val_batch_size'])

    def on_train_epoch_end(self):
        # [scheduler.step() for scheduler in self.lr_schedulers()]
        self.lr_schedulers().step()
        return super().on_train_epoch_end()
    