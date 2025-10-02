from ml.model.id import *
from ml.utils import *
from ml.dataset.dataset import *
import sys
from ml.config import config
from pytorch_lightning import Trainer
from pytorch_lightning.loggers import CSVLogger
import pytorch_lightning as pl
import os
from pytorch_lightning.callbacks import ModelCheckpoint

pl.seed_everything(42)
torch.set_float32_matmul_precision('high')

exp_name, test_subj = sys.argv[1], sys.argv[2]
config['exp_name'] = 'id_'+exp_name
config['test_subj'] = test_subj
ikf_exp_name = sys.argv[3]

if not os.path.exists(config['ckpt_path']+f"pl_id_model_{exp_name}/"):
    os.makedirs(config['ckpt_path']+f"pl_id_model_{exp_name}/")

if not os.path.exists(config['log_path']+f"pl_id_model_{exp_name}/"):
    os.makedirs(config['log_path']+f"pl_id_model_{exp_name}/")

if not os.path.exists(config['fig_path']+f"pl_id_model_{exp_name}/"):
    os.makedirs(config['fig_path']+f"pl_id_model_{exp_name}/")

if not os.path.exists(config['fig_path']+f"pl_id_model_{exp_name}/{test_subj}/"):
    os.makedirs(config['fig_path']+f"pl_id_model_{exp_name}/{test_subj}/")

checkpoint_callback = ModelCheckpoint(
    dirpath=config['ckpt_path']+f"pl_id_model_{exp_name}/",
    filename=test_subj+"_{epoch:03d}",
    every_n_epochs=40,
    save_top_k=-1,
)

train_data = ACLDataset(config['data_path'], [subj for subj in config['subj_list'] if subj != test_subj])
val_data = ACLDataset(config['data_path'], [test_subj])

cali_dist = train_data.get_kam_mean_bin()

train_dataloader = DataLoader(train_data, batch_size=32, shuffle=True, num_workers=15, collate_fn=ACLDataset.collate_fn)
val_dataloader = DataLoader(val_data, batch_size=32, shuffle=False, num_workers=15, collate_fn=ACLDataset.collate_fn)
fig_save_path = config['fig_path']+f"pl_id_model_{exp_name}/{test_subj}/"

model = ACLModule(config['ikf_ckpt_prefix']+ ikf_exp_name +f"/{test_subj}_epoch=099.ckpt" if config['ikf_ckpt_epoch'] != 0 else None, subj=test_subj, fig_save_path=fig_save_path, fig_save_freq=config['fig_save_freq'], cali_dist = cali_dist, ik_ckpt_path=config['ik_ckpt_prefix']+ config['ik_exp_name']+f"/epoch={config['ik_ckpt_epoch']}.ckpt" if config['ik_ckpt_epoch'] != 0 else None)
# model = ACLModuleNOBSP(config['ik_ckpt_prefix']+ config['ik_exp_name']+f"/epoch={config['ik_ckpt_epoch']}.ckpt" if config['ik_ckpt_epoch'] != 0 else None, subj=test_subj, fig_save_path=fig_save_path, fig_save_freq=config['fig_save_freq'])

if config['log_on']:
    logger = CSVLogger(save_dir=config['log_path']+f"pl_id_model_{exp_name}/", name=test_subj)
    logger.log_hyperparams(config)


trainer = Trainer(accelerator='gpu', 
                  check_val_every_n_epoch=2, 
                  devices=[0], 
                  max_epochs=config['epochs'], 
                  logger=logger if config['log_on'] else None, 
                  enable_checkpointing=True,   
                  default_root_dir=config['ckpt_path']+f"pl_id_model_{exp_name}/", 
                  callbacks=[checkpoint_callback])
                #   profiler="advanced",)

# trainer.fit(model, train_dataloaders=train_dataloader, val_dataloaders=val_dataloader, ckpt_path=config['ckpt_path']+f"pl_id_model_test_newik_120_130_noshortcut/{test_subj}_epoch=099.ckpt")
trainer.fit(model, train_dataloaders=train_dataloader, val_dataloaders=val_dataloader)






    
    