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

if not os.path.exists(config['log_path']+f"pl_id_model_{exp_name}_test/"):
    os.makedirs(config['log_path']+f"pl_id_model_{exp_name}_test/")

if not os.path.exists(config['fig_path']+f"pl_id_model_{exp_name}_test/"):
    os.makedirs(config['fig_path']+f"pl_id_model_{exp_name}_test/")

if not os.path.exists(config['fig_path']+f"pl_id_model_{exp_name}_test/{test_subj}/"):
    os.makedirs(config['fig_path']+f"pl_id_model_{exp_name}_test/{test_subj}/")


val_data = ACLDataset(config['data_path'], [test_subj])

val_dataloader = DataLoader(val_data, batch_size=config['val_batch_size'], shuffle=False, num_workers=15, collate_fn=ACLDataset.collate_fn)
fig_save_path = config['fig_path']+f"pl_id_model_{exp_name}_test/{test_subj}/"

model = ACLModule.load_from_checkpoint(config['id_ckpt_prefix']+config['id_exp_name']+f"/{test_subj}_epoch={config['id_ckpt_epoch']:03}.ckpt", ckpt_path= config['ik_ckpt_prefix']+ config['ik_exp_name']+f"/epoch={config['ik_ckpt_epoch']}.ckpt", subj=test_subj, fig_save_path=fig_save_path, fig_save_freq=config['fig_save_freq'])

if config['log_on']:
    logger = CSVLogger(save_dir=config['log_path']+f"pl_id_model_{exp_name}_test/", name=test_subj)
    logger.log_hyperparams(config)


trainer = Trainer(accelerator='gpu', 
                  check_val_every_n_epoch=10, 
                  devices=[0], 
                  max_epochs=config['epochs'], 
                  logger=logger if config['log_on'] else None, 
                  default_root_dir=config['ckpt_path']+f"pl_id_model_{exp_name}_test/", 
)


trainer.test(model, dataloaders=val_dataloader)






    
    