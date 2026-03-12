"""
Lightweight wrapper around Intel RealSense to read aligned depth+color frames
and convert pixel coordinates to 3D coordinates.

Notes:
- Streams are explicitly configured (depth + color).
- Temporal filtering is applied to the depth frame.
- get_pixel_coordinates returns averaged X,Y and median Z and median distance.
"""

from __future__ import annotations
import cv2
import pyrealsense2 as rs
import numpy as np
import math
import statistics
from typing import List, Optional, Tuple

class DepthCameraRealSense:
    def __init__(self, camera_type: Optional[str] = None) -> None:
        self.pipeline = rs.pipeline()
        self.config = rs.config()

        # Explicitly enable depth and color streams (width, height, format, fps)
        # Adjust resolution/fps as needed for your device.
        self.config.enable_stream(rs.stream.depth, 640, 480, rs.format.z16, 30)
        self.config.enable_stream(rs.stream.color, 640, 480, rs.format.bgr8, 30)

        pipeline_wrapper = rs.pipeline_wrapper(self.pipeline)
        pipeline_profile = self.config.resolve(pipeline_wrapper)
        self.camera_device = pipeline_profile.get_device()
        self.depth_sensor = self.camera_device.first_depth_sensor()
        self.intr = None

        # Align depth frames to the color stream for pixel correspondence
        self.align = rs.align(rs.stream.color)

        # Per-read_frames storage
        self.color_frame = None
        self.depth_frame = None

        # Check that an RGB camera exists on the device
        found_rgb = False
        for s in self.camera_device.sensors:
            if s.get_info(rs.camera_info.name) == 'RGB Camera':
                found_rgb = True
                break

        if not found_rgb:
            raise RuntimeError("No depth RGB camera found")

        self.create_filters()

    def create_filters(self) -> None:
        """Create frame filters (temporal, additional filters can be added)."""
        self.temporal_f = rs.temporal_filter()
        # ...existing code... (additional filters may be added here)

    def start_streaming(self) -> None:
        """Start the RealSense pipeline and gather intrinsics for depth stream."""
        cfg = self.pipeline.start(self.config)

        # Get depth camera intrinsics after starting the pipeline
        profile = cfg.get_stream(rs.stream.depth)
        self.intr = profile.as_video_stream_profile().get_intrinsics()

    def stop_streaming(self) -> None:
        """Stop the pipeline cleanly."""
        self.pipeline.stop()

    def read_frame(self) -> Tuple[np.ndarray, np.ndarray]:
        """
        Wait for aligned frames, apply temporal filtering to depth, and return
        (depth_image, color_image_rgb) as numpy arrays.
        """
        frames = self.pipeline.wait_for_frames()

        # Align depth to color and obtain aligned frames
        aligned_frames = self.align.process(frames)
        aligned_depth_frame = aligned_frames.get_depth_frame()
        color_frame = aligned_frames.get_color_frame()

        if not aligned_depth_frame or not color_frame:
            raise RuntimeError("No valid frames read")

        # Apply temporal filter to the depth frame (not the color frame)
        filtered_depth = self.temporal_f.process(aligned_depth_frame)

        # Store frames for later coordinate computations
        self.depth_frame = filtered_depth
        self.color_frame = color_frame

        # Convert to numpy arrays for further processing/display
        depth_image = np.asanyarray(filtered_depth.get_data())
        color_image = np.asanyarray(color_frame.get_data())

        # Convert BGR to RGB for consistency with most image libraries
        return depth_image, cv2.cvtColor(color_image, cv2.COLOR_BGR2RGB)

    def get_pixel_coordinates(self, x_coords: List[int], y_coords: List[int]) -> Tuple[float, float, float, float]:
        """
        Given lists of pixel coordinates (same length), compute 3D coordinates:
        - final_x: average X (meters)
        - final_y: average Y (meters) [note: positive y points down in camera coords]
        - final_z: median Z (meters)
        - final_distance: median euclidean distance (meters)

        Raises ValueError if frames are not available or input lists are invalid.
        """
        if self.depth_frame is None or self.color_frame is None:
            raise ValueError("No valid frames available. Call read_frame() first.")

        if not x_coords or not y_coords or len(x_coords) != len(y_coords):
            raise ValueError("x_coords and y_coords must be non-empty lists of equal length.")

        color_intrin = self.color_frame.profile.as_video_stream_profile().intrinsics

        all_xs: List[float] = []
        all_ys: List[float] = []
        all_zs: List[float] = []
        distances: List[float] = []

        for x, y in zip(x_coords, y_coords):
            # Ensure integers for pixel access
            xi, yi = int(x), int(y)
            depth = self.depth_frame.get_distance(xi, yi)
            # Deproject pixel to 3D point (meters)
            dx, dy, dz = rs.rs2_deproject_pixel_to_point(color_intrin, [xi, yi], depth)
            distance = math.sqrt(dx * dx + dy * dy + dz * dz)

            all_xs.append(dx)
            all_ys.append(dy)
            all_zs.append(dz)
            distances.append(distance)

        count = len(all_xs)
        if count == 0:
            raise ValueError("No valid coordinate entries processed.")

        final_x = sum(all_xs) / count
        final_y = sum(all_ys) / count
        final_z = statistics.median(all_zs)
        final_distance = statistics.median(distances)

        # REMEMBER: Positive y-axis points down in camera coordinate system
        print("Final x, y, z:", final_x, final_y, final_z)
        return final_x, final_y, final_z, final_distance