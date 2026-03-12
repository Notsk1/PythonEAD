"""
TrainingHandler: manages loading datasets and training hyperparameters for object detection.

- Use load_coco() to get train/test dataloaders for COCO 2017.
- TrainingHandler stores optimizer, loss function, and dataloaders.
"""

import torch
import torchvision
from Utils import coco_collate_v2
from typing import Optional, Any, Tuple

def load_coco() -> Tuple[torch.utils.data.DataLoader, torch.utils.data.DataLoader]:
    """
    Load COCO 2017 train/val datasets and wrap for transforms v2.
    Returns train and val dataloaders.
    """
    train_dataset = torchvision.datasets.CocoDetection(
        root="../datasets/coco-2017/train2017",
        annFile="../datasets/coco-2017/annotations/instances_train2017.json",
        transforms=None
    )
    val_dataset = torchvision.datasets.CocoDetection(
        root="../datasets/coco-2017/val2017",
        annFile="../datasets/coco-2017/annotations/instances_val2017.json",
        transforms=None
    )
    # Wrap for transforms v2 compatibility
    train_dataset = torchvision.datasets.wrap_dataset_for_transforms_v2(train_dataset)
    val_dataset = torchvision.datasets.wrap_dataset_for_transforms_v2(val_dataset)
    # Add datasets to dataloaders
    train_dataloader = torch.utils.data.DataLoader(
        train_dataset, batch_size=2, shuffle=True, collate_fn=coco_collate_v2
    )
    val_dataloader = torch.utils.data.DataLoader(
        val_dataset, batch_size=2, shuffle=True, collate_fn=coco_collate_v2
    )
    return train_dataloader, val_dataloader

class TrainingHandler:
    """
    Handles hyperparameters and functions needed to train a model.
    Stores optimizer, loss function, and train/test dataloaders.
    """
    def __init__(self, optimizer: Optional[Any], loss_function: Optional[Any], dataset: str = "coco-2017") -> None:
        self.optimizer = optimizer
        self.loss_function = loss_function
        self.train_loader: Optional[torch.utils.data.DataLoader] = None
        self.test_loader: Optional[torch.utils.data.DataLoader] = None

        if dataset == "coco-2017":
            self.train_loader, self.test_loader = load_coco()

