"""
Simple wrapper for MediaPipe hand landmark detection using the HandLandmarker task.

- Use create_model() to initialize the model (optionally provide a model path).
- detect_async(frame, frame_number) sends frames to the model in live-stream mode.
- get_results() and draw_results(frame) provide access to latest results.
"""
from __future__ import annotations
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision
from typing import Optional, Any

hand_model_path = "hand_landmarker.task"

mp_drawing = mp.solutions.drawing_utils

class HandTracker:
    def __init__(self, model_path: str = hand_model_path) -> None:
        """
        Initialize tracker state. Call create_model() to load the model.
        """
        # Store references to task classes to avoid repeated lookups
        self._base_options = mp.tasks.BaseOptions
        self._hand_landmarker_cls = mp.tasks.vision.HandLandmarker
        self._hand_landmarker_options = mp.tasks.vision.HandLandmarkerOptions
        self._running_mode = mp.tasks.vision.RunningMode

        # Model/runtime objects (created by create_model)
        self.hand_marker: Optional[vision.HandLandmarker] = None
        self.hand_landmarker_result: Optional[Any] = None
        self.model_path = model_path

    def create_model(self) -> None:
        """
        Create the HandLandmarker model for LIVE_STREAM detection. Safe to call
        multiple times; previous model (if any) will be replaced.
        """
        # Build options for live streaming with a result callback that saves results
        try:
            options = self._hand_landmarker_options(
                base_options=self._base_options(model_asset_path=self.model_path),
                running_mode=self._running_mode.LIVE_STREAM,
                num_hands=1,
                min_hand_detection_confidence=0.2,
                min_hand_presence_confidence=0.3,
                min_tracking_confidence=0.15,
                result_callback=self.save_results
            )
            # Create or recreate the model instance
            if self.hand_marker is not None:
                try:
                    self.hand_marker.close()
                except Exception:
                    pass
            self.hand_marker = self._hand_landmarker_cls.create_from_options(options)
        except Exception as e:
            # Keep the failure explicit for calling code to handle
            raise RuntimeError(f"Failed to create hand landmarker model: {e}") from e

    def detect_async(self, frame: Any, frame_number: int) -> None:
        """
        Send a frame to the model asynchronously. Frame should be an RGB image (numpy array).
        frame_number is typically a monotonically increasing integer (e.g. timestamp or frame index).
        """
        if self.hand_marker is None:
            raise RuntimeError("Hand marker model not created. Call create_model() first.")
        try:
            mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=frame)
            self.hand_marker.detect_async(mp_image, frame_number)
        except Exception:
            # Do not raise here to avoid crashing the live loop; caller may log if needed.
            return

    def save_results(self, results: Any, output_image: Any, timestamp_ms: int) -> None:
        """Callback used by the HandLandmarker to save results from the live stream."""
        self.hand_landmarker_result = results

    def get_results(self) -> Optional[Any]:
        """Return the most recent HandLandmarker results (or None if none available)."""
        return self.hand_landmarker_result

    def draw_results(self, frame: Any) -> Any:
        """
        Draw saved hand landmarks onto the provided frame (in-place) and return it.
        If no landmarks are available this returns the original frame unmodified.
        """
        results = self.hand_landmarker_result
        if not results:
            return frame
        # results.hand_landmarks may be a list of landmark lists; guard access
        hand_landmarks_list = getattr(results, "hand_landmarks", None)
        if not hand_landmarks_list:
            return frame
        try:
            for hand_landmarks in hand_landmarks_list:
                # Use MediaPipe drawing utilities; connection/styles can be added if desired.
                mp_drawing.draw_landmarks(frame, hand_landmarks)
        except Exception:
            # Drawing failure should not crash the caller; return original frame
            return frame
        return frame