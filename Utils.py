"""
Utils: helper functions and classes for dataset loading, batching, and global state/timer management.

- load_dataset: loads and visualizes COCO-2017 validation split using FiftyOne.
- coco_collate/coco_collate_v2: custom collate functions for PyTorch DataLoader.
- GlobalInterruptTimer: manages sound timeout logic.
- GlobalStates: stores experiment-wide state.
- object_options: mapping from object names to class indices.
"""

import fiftyone as fo
import fiftyone.zoo as foz
import time
import torch
from torchvision import transforms



def load_dataset(name: str = "coco-2017") -> None:
    """
    Load and visualize the COCO-2017 validation split using FiftyOne.
    """
    print(foz.list_zoo_datasets())

    dataset = fo.Dataset.from_dir(
        dataset_type=fo.types.COCODetectionDataset,
        data_path="../datasets/coco-2017/val2017/",
        labels_path="../datasets/coco-2017/annotations/instances_val2017.json",
        include_id=True
    )
    dataset.name = "coco-2017"
    dataset.persistent = False

    # Launch FiftyOne app for visualization
    session = fo.launch_app(dataset)
    session.wait()

def coco_collate(batch: list) -> tuple:
    """
    Collate function for batches with variable image sizes.
    Returns (tensor_data, target_list).
    """
    data = [torch.tensor(item[0]) for item in batch]
    target = [item[1] for item in batch]
    return torch.tensor(data), target

def coco_collate_v2(batch: list) -> tuple:
    """
    Collate function for COCO batches with transforms and bounding box resizing.
    Skips batches with missing targets.
    Returns (stacked_data, target_list) or (None, None) if batch is invalid.
    """
    transform_coco = transforms.Compose([
        transforms.ToTensor(),
        transforms.Resize((480, 640))
    ])
    transform_coco_bbox = transforms.v2.Compose([
        transforms.v2.Resize((480, 640))
    ])
    data = []
    target = []
    for item in batch:
        try:
            data_item = transform_coco(item[0])
            item[1]["boxes"] = transform_coco_bbox(item[1]["boxes"])
            target.append(item[1])
            data.append(data_item)
        except KeyError:
            # Skip batches with images with no targets present
            return None, None
    return torch.stack(data), target

class GlobalInterruptTimer:
    """
    Timer to pause target sound if not detected for a threshold time.
    """
    def __init__(self, sound_handler: object) -> None:
        self.sound_handler = sound_handler
        self.target_timer: float = None
    
    def check_target_timer(self) -> None:
        if self.target_timer is None:
            self.target_timer = time.time()
        else:
            # Pause sound if over 5 seconds since last detection
            if time.time() - self.target_timer > 5:
                self.sound_handler.pause_target_sound()

    def reset_target_timer(self) -> None:
        self.target_timer = None

class GlobalStates:
    """
    Global states to handle information flow across files.
    TODO: A more sophisticated software design choice should be considered.
    """
    def __init__(self) -> None:
        self.detection_on: bool = False
        self.object_for_detection: int = 39  # Base case bottle
        self.object_for_detection_name: str = "bottle"

# Mapping from object names to COCO class indices
object_options = {
    "bottle": 39,
    "frisbee": 29,
    "cup": 41,
    "spoon": 44,
    "bowl": 45,
    "mouse": 64,
    "book": 73
}