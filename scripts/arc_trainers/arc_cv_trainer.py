import json

import torch
from pathlib import Path

from arc_trainer import nnUNetTrainer_ARC30


class nnUNetTrainer_ARCcv12(nnUNetTrainer_ARC30):
    def __init__(self, plans, configuration, fold, dataset_json, device=torch.device("cuda")):
        super().__init__(plans, configuration, fold, dataset_json, device=device)
        self.num_epochs = 12
        self.num_iterations_per_epoch = 40
        self.num_val_iterations_per_epoch = 12
        self.save_every = 3

    def do_split(self):
        path = Path(self.preprocessed_dataset_folder_base) / "arc_cv_splits_v1.json"
        group = json.loads(path.read_text(encoding="utf-8"))["folds"][int(self.fold)]
        self.print_to_log_file(
            f"ARC outer fold {group['fold']}: {len(group['fit'])} training, "
            f"{len(group['selection'])} checkpoint selection, {len(group['outer'])} outer evaluation."
        )
        return group["fit"], group["selection"]
