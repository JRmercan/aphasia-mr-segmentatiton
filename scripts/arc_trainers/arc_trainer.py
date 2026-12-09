from pathlib import Path

import torch
from nnunetv2.training.nnUNetTrainer.nnUNetTrainer import nnUNetTrainer


class nnUNetTrainer_ARC30(nnUNetTrainer):
    def __init__(self, plans, configuration, fold, dataset_json, device=torch.device("cuda")):
        super().__init__(plans, configuration, fold, dataset_json, device=device)
        self.initial_lr = 0.001
        self.num_epochs = 30
        self.num_iterations_per_epoch = 64
        self.num_val_iterations_per_epoch = 20
        self.save_every = 5

    def save_checkpoint(self, filename):
        if self.local_rank != 0 or self.disable_checkpointing:
            return super().save_checkpoint(filename)
        output = Path(filename)
        temporary = output.with_suffix(".inprogress.pth")
        super().save_checkpoint(str(temporary))
        temporary.replace(output)
