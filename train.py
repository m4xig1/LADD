import argparse
import os
import torch
from torch.utils.data import DataLoader

import lightning as L
from pytorch_lightning.loggers import TensorBoardLogger
from pytorch_lightning.callbacks import ModelCheckpoint, LearningRateMonitor

from utils import load_config
from dataset import BaseDistillationDataset
from train_utils import LADDDistillationModule


DEFAULT_CONFIG = {
    "student_learning_rate":1e-4,
    "disc_learning_rate":5e-4,
    "adv_loss_weight": 1.0,
    "distill_loss_weight": 1.0,
    "batch_size": 8,
    "num_workers": 16,
    "prediction_type": "flow_matching",
    "img_size": 64,
}


if __name__ == "__main__":
    config = load_config("./config.yaml")
    L.seed_everything(42)

    dataset = BaseDistillationDataset()
    dataloader = DataLoader(dataset, batch_size=config["batch_size"], num_workers=config.get("num_workers", torch.cuda.device_count() * 8))
    
    model = LADDDistillationModule(config)
    trainer = L.Trainer(
        accelerator="gpu",
        devices=torch.cuda.device_count(),
        strategy="ddp" if torch.cuda.device_count() > 1 else "auto",
        max_steps=config["train_steps"],
        logger=TensorBoardLogger(save_dir="logs/", name="LADD"),
        callbacks=[] # TODO: add callbacks
    )
    
    trainer.fit(model, dataloader) 