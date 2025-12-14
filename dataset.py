import torch
from torch.utils.data import Dataset, DataLoader, DistributedSampler
import lightning as L

class BaseDistillationDataset(Dataset):
    def __init__(self):
        pass
        
    def __len__(self):
        return 100
        
    def __getitem__(self, idx):
        # Dummy data
        return {
            "latents": torch.randn(4, 32, 32), # 4 channels, 32x32 latent
            "condition": torch.randn(128)      # Dummy condition
        }

class LatentDataModule(L.LightningDataModule):
    def __init__(self, dataset: Dataset, batch_size: int = 32, num_workers: int = 4):
        super().__init__()
        self.dataset = dataset
        self.batch_size = batch_size
        self.num_workers = num_workers

    def train_dataloader(self):
        return DataLoader(self.dataset, batch_size=self.batch_size, shuffle=True,
                          num_workers=self.num_workers, pin_memory=True)

