from ml.dataset.amass_data import *
from ml.model.ik import *
from ml.utils import *
from ml.dataset.dataset import *
import sys
from ml.config import config
from pytorch_lightning import Trainer
import os
from pytorch_lightning.callbacks import ModelCheckpoint
from lightning.pytorch.loggers import CSVLogger

pl.seed_everything(42)
torch.set_float32_matmul_precision('high')

exp_name = sys.argv[1]
config['exp_name'] = 'ik_'+exp_name

with h5py.File(config['amass_path'], 'r') as f:
    subj_list = list(f.keys())
subj_list = np.random.permutation(subj_list)

train_data = AMASSDataset(config['amass_path'], subj_list[:int(len(subj_list)*config['train_ratio'])])
val_data = ACLDataset(config['data_path'], ['GYB'])
train_dataloader = DataLoader(train_data, batch_size=config['train_batch_size'], shuffle=True, num_workers=8, collate_fn=AMASSDataset.collate_fn, drop_last=True)
val_dataloader = DataLoader(val_data, batch_size=1, shuffle=False, num_workers=8, collate_fn=ACLDataset.collate_fn, drop_last=True)

if not os.path.exists(config['ckpt_path']+f"pl_ik_model_{exp_name}/"):
    os.makedirs(config['ckpt_path']+f"pl_ik_model_{exp_name}/")

if not os.path.exists(config['fig_path'] +f"pl_{config['exp_name']}/" ):
    os.makedirs(config['fig_path'] +f"pl_{config['exp_name']}/")

checkpoint_callback = ModelCheckpoint(
    dirpath=config['ckpt_path']+f"pl_ik_model_{exp_name}/",
    filename="{epoch:03d}",
    every_n_epochs=20,
    save_top_k=-1,
)

model = IKModule()
logger = CSVLogger(save_dir=config['log_path']+f"pl_ik_model/", name=exp_name)
logger.log_hyperparams(config)
trainer = Trainer(accelerator='gpu', 
                    check_val_every_n_epoch=10, 
                    devices=[0, 1, 2], 
                    max_epochs=500, 
                    logger=logger, 
                    enable_checkpointing=True, 
                    default_root_dir=config['ckpt_path']+f"pl_ik_model/", 
                    callbacks=[checkpoint_callback],)
                    # strategy=DDPStrategy(gradient_as_bucket_view=True))

trainer.fit(model, train_dataloaders=train_dataloader, val_dataloaders=val_dataloader)





    
    