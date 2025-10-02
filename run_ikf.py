from ml.model.ikf import *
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
config['exp_name'] = 'ikf_'+exp_name
config['test_subj'] = test_subj


if not os.path.exists(config['ckpt_path']+f"pl_ikf_model_{exp_name}/"):
    os.makedirs(config['ckpt_path']+f"pl_ikf_model_{exp_name}/")

if not os.path.exists(config['log_path']+f"pl_ikf_model_{exp_name}/"):
    os.makedirs(config['log_path']+f"pl_ikf_model_{exp_name}/")

checkpoint_callback = ModelCheckpoint(
    dirpath=config['ckpt_path']+f"pl_ikf_model_{exp_name}/",
    filename=test_subj+"_{epoch:03d}",
    every_n_epochs=50,
    save_top_k=-1,
)

train_data = ACLDataset(config['data_path'], [subj for subj in config['subj_list'] if subj != test_subj])
val_data = ACLDataset(config['data_path'], [test_subj])

train_dataloader = DataLoader(train_data, batch_size=config['train_batch_size'], shuffle=True, num_workers=15, collate_fn=ACLDataset.collate_fn)
val_dataloader = DataLoader(val_data, batch_size=config['val_batch_size'], shuffle=False, num_workers=15, collate_fn=ACLDataset.collate_fn)
fig_save_path = config['fig_path']+f"pl_id_model_{exp_name}/{test_subj}/"

model = IKFModule(config['ik_ckpt_prefix']+ config['ik_exp_name']+f"/epoch={config['ik_ckpt_epoch']}.ckpt" if config['ik_ckpt_epoch'] != 0 else None, subj=test_subj)

logger = CSVLogger(save_dir=config['log_path']+f"pl_ikf_model_{exp_name}/", name=test_subj)
logger.log_hyperparams(config)


trainer = Trainer(accelerator='gpu', 
                  check_val_every_n_epoch=10, 
                  devices=[0], 
                  max_epochs=config['fine_tune_epoch'], 
                  logger=logger if config['log_on'] else None, 
                  enable_checkpointing=True,   
                  default_root_dir=config['ckpt_path']+f"pl_ikf_model_{exp_name}/", 
                  callbacks=[checkpoint_callback])

trainer.fit(model, train_dataloaders=train_dataloader, val_dataloaders=val_dataloader) 