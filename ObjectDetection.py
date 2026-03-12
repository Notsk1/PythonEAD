"""
ObjectDetection: unified interface for object detection using YOLOv11 or Faster RCNN.

- Use evaluate_frame(frame) to get predictions from the selected model.
- Use get_first_class_detection(...) to extract the most confident bounding box for a target class.
"""

from torchvision.io.image import read_image
from torchvision.models.detection import fasterrcnn_resnet50_fpn_v2, FasterRCNN_ResNet50_FPN_V2_Weights
from torchvision.utils import draw_bounding_boxes
from torchvision.transforms.functional import to_pil_image
from torchvision import transforms
import torch
import torchvision

from TrainingHandler import TrainingHandler
from ultralytics import YOLO
from typing import Any, Optional, List

def load_faster_RCNN() -> torch.nn.Module:
    """Load Faster RCNN model with pretrained weights."""
    weights = FasterRCNN_ResNet50_FPN_V2_Weights.DEFAULT
    model = fasterrcnn_resnet50_fpn_v2(weights=weights, box_score_thresh=0.9)
    return model

def load_yolov11() -> YOLO:
    """Load YOLOv11 model from local weights file."""
    return YOLO("yolo11l.pt")
    # Alternative: return torch.hub.load('ultralytics/yolov5', 'yolov5s', pretrained=True)

class ObjectDetection:
    """
    Object detection class for finding the bounding box for the wanted object.
    Allows using different backbones for object detection.
    """
    def __init__(self, model_type: Optional[str] = None) -> None:
        self.model: Optional[Any] = None
        self.preprocess: Optional[Any] = None

        # Select and load model
        if model_type == "Faster_RCCN":
            self.model = load_faster_RCNN()
            self.model.eval()
        elif model_type == "YOLOv11":
            self.model = load_yolov11()
            print(self.model.names)

        # Set device and move model
        self.device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
        print(self.device)
        if self.model is not None:
            self.model.to(self.device)
    
    def train(self) -> None:
        """
        Train the loaded model with the given dataset.
        """
        self.model.train()
        trainingHandler = TrainingHandler(None, None)

        for batch in iter(trainingHandler.train_loader):
            # Skip empty batches (e.g. missing bboxes)
            if batch[0] is not None:
                imgs = batch[0].to(self.device)
                print(batch[1])
                targets = [{k: v.to(self.device) if isinstance(v, torch.Tensor) else
                            v for k, v in t.items()} for t in batch[1]]
                output = self.model(imgs, targets)
                print(output)

    def test(self, dataloader: Any) -> None:
        """
        Test the model with dataset val/test data.
        """
        pass
    
    def evaluate_frame(self, frame: Any) -> Any:
        """
        Use the model to predict from a frame of the camera system.
        """
        # If needed, add transforms here for non-YOLO models
        prediction = self.model(frame)
        return prediction
    
    def get_first_class_detection(self, detection_result: Any, target_class: int) -> Optional[List[Any]]:
        """
        From the detection result get the most confident result for target class
        detection, if there are any.
        Returns [x1, y1, x2, y2] or None.
        """
        if detection_result.cls.nelement() != 0:
            for i in range(detection_result.cls.shape[0]):
                if detection_result.cls[i] == target_class:
                    detection_array = detection_result.xyxy[i]
                    return [detection_array[0], detection_array[1], detection_array[2], detection_array[3]]
        return None

    @classmethod
    def loss_function(cls):
        """Placeholder for custom loss function."""
        pass