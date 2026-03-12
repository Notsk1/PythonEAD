# Python Audio Object Detection

A comprehensive Python application for real-time object detection and audio feedback using depth cameras, computer vision, and spatial audio. This project facilitates data collection for experiments involving hand-object interactions with auditory guidance.

Below is a diagram explaining what does the system do and an example of an image and it's corresponding depth map


![System diagram](system_diagram.png)

![Image from camera and it's corresponding depth map](depth_image.png)

## Features

- **Multi-Modal Detection**: Supports both YOLOv11 and Faster R-CNN for object detection
- **Depth Sensing**: Compatible with Intel RealSense and Stereolabs ZED cameras
- **Hand Tracking**: Real-time hand landmark detection using MediaPipe
- **Spatial Audio**: 3D sound positioning using OpenAL for immersive audio feedback
- **GUI Interface**: Tkinter-based control interface for experiment configuration
- **Multiple Run Types**: Supports normal, silent, and target-only audio modes

## Installation

### Prerequisites

- Python 3.11+
- Compatible out of box with ZED depth camera (Intel RealSense can also be used with minimal modifications to the DepthCamera class)
- Audio output device supporting OpenAL

### Setup

1. Clone the repository

2. Install dependencies
   - install python=3.11.10
   - pip install torch==2.3.0 torchvision==0.18.0 --index-url https://download.pytorch.org/whl/cu118
   - pip install -r requirements.txt

3. Ensure camera drivers and packages are installed:
   - For RealSense: Install Intel RealSense SDK (pip install pyrealsense2)
   - For ZED: Install Stereolabs ZED SDK (https://www.stereolabs.com/docs/development/python/install)

4. Download required model files:
   - Place YOLO model weights yolo11l.pt in the project root
   - Ensure Google's MediaPipe hand_landmarker.task is present for hand tracking

## Usage

### Basic Execution

Run the main application:
```bash
python main.py [run_type]
```

Where `run_type` can be:
- `normal` (default): Full audio feedback
- `silent`: No audio output
- `just_target`: Only target object audio

### GUI Control

The application launches a Tkinter interface for:
- Configuring experiment parameters
- Selecting object permutations
- Starting/stopping data collection runs
- Monitoring real-time status

### Data Collection

The system collects data on:
- Hand positions relative to target objects
- Detection timings and success rates
- Spatial relationships between objects
- Audio feedback effectiveness

Data is saved to `./collected_data/` as JSON files with timestamps.

## Configuration

### Camera Selection

Modify camera initialization in `main.py`:
```python
# For RealSense
depthCamera = DepthCameraRealSense()

# For ZED
depthCamera = DepthCameraZed() (RECOMMENDED)
```

### Object Detection Model

Configure model type in `ObjectDetection.py`:
```python
detection = ObjectDetection(model_type="YOLOv11")  # or "Faster_RCNN"
```

### Audio Settings

Adjust sound parameters in `SoundHandler.py`:
- Reference distances
- Roll-off factors
- Gain levels for different run types

## Project Structure

```
python_audio_object_detection/
├── main.py                 # Main application entry point
├── MainWindow.py           # Tkinter GUI interface
├── ObjectDetection.py      # Object detection wrapper (YOLO/Faster RCNN)
├── SoundHandler.py         # Spatial audio management
├── HandTracking.py         # MediaPipe hand landmark detection
├── DepthCamera.py          # Intel RealSense camera wrapper
├── DepthCameraZed.py       # Stereolabs ZED camera wrapper
├── DataLogger.py           # Experiment data logging
├── PermutationHandler.py   # Object placement permutations
├── Utils.py                # Helper functions and global state
├── TrainingHandler.py      # Model training utilities
├── GenerateSine.py         # Audio signal generation
├── requirements.txt        # Python dependencies
├── hand_landmarker.task    # MediaPipe hand tracking model
├── yolo11l.pt             # YOLOv11 model weights
├── object_sounds/          # Object-specific audio files
├── Sound_effects/          # General sound effects
```

## Dependencies

All Python dependencies are listed in `requirements.txt`. Key libraries include:
- PyTorch and TorchVision for deep learning
- OpenCV for computer vision
- MediaPipe for hand tracking
- OpenAL for spatial audio
- PyRealSense2 for Intel RealSense cameras
- PyZED for Stereolabs ZED cameras
- Ultralytics YOLO for object detection
- Tkinter for GUI (built-in)
- NumPy, SciPy for numerical computations

## License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

## Acknowledgments

- MediaPipe for hand tracking capabilities
- Ultralytics for YOLO implementations
- Intel RealSense and Stereolabs ZED for depth sensing
- OpenAL for spatial audio processing