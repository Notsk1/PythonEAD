"""
Wrapper around Stereolabs ZED SDK to read depth+color frames and convert
pixel coordinates from the point cloud into 3D coordinates.

Improvements:
- Type hints and docstrings.
- Proper camera open/close and error handling.
- Robust extraction of XYZ values from the point cloud and NaN checks.
- Correct return of aggregated median distance.
"""

from __future__ import annotations
import pyzed.sl as sl
import cv2
import numpy as np
import math
import statistics
import time
from typing import List, Optional, Tuple

class DepthCameraZed:
    def __init__(self, camera_type: Optional[str] = None) -> None:
        # Create a ZED camera object
        self.zed_camera = sl.Camera()
        self.zed_camera.close()

        # Set configuration parameters
        input_type = sl.InputType()
        init = sl.InitParameters(input_t=input_type)
        init.sdk_verbose = 0
        init.camera_resolution = sl.RESOLUTION.HD720
        init.depth_mode = sl.DEPTH_MODE.PERFORMANCE
        init.coordinate_units = sl.UNIT.METER

        # Open the camera and validate
        err = self.zed_camera.open(init)
        time.sleep(0.5)
        if err != sl.ERROR_CODE.SUCCESS:
            # Close and raise so calling code can handle it
            self.zed_camera.close()
            raise RuntimeError(f"ZED camera open failed: {repr(err)}")

        # Set runtime parameters after opening the camera
        self.runtime = sl.RuntimeParameters()
        # Prepare image size and buffers
        self.image_size = self.zed_camera.get_camera_information().camera_configuration.resolution

        # Declare sl.Mat containers
        self.image_zed = sl.Mat(self.image_size.width, self.image_size.height, sl.MAT_TYPE.U8_C4)
        self.depth_image_zed = sl.Mat(self.image_size.width, self.image_size.height, sl.MAT_TYPE.U8_C4)
        self.point_cloud = sl.Mat()

        # Position parameter placeholders
        self.zed_pose = sl.Pose()
        self.py_translation = sl.Translation()
        self.pose_data = sl.Transform()

    def stop_streaming(self) -> None:
        """Close the ZED camera cleanly."""
        if self.zed_camera is not None:
            self.zed_camera.close()

    def start_streaming(self) -> None:
        """Placeholder: camera already opened in __init__."""
        pass

    def read_frame(self) -> Tuple[sl.Mat, np.ndarray]:
        """
        Grab a frame from ZED, retrieve depth image and left RGB image,
        and the XYZRGBA point cloud. Returns (depth_mat, image_array).
        Raises RuntimeError if no frame is captured.
        """
        err = self.zed_camera.grab(self.runtime)
        if err == sl.ERROR_CODE.SUCCESS:
            # Retrieve images and point cloud
            self.zed_camera.retrieve_image(self.image_zed, sl.VIEW.LEFT, sl.MEM.CPU, self.image_size)
            self.zed_camera.retrieve_measure(self.depth_image_zed, sl.MEASURE.DEPTH, sl.MEM.CPU, self.image_size)
            self.zed_camera.retrieve_measure(self.point_cloud, sl.MEASURE.XYZRGBA, sl.MEM.CPU, self.image_size)

            # Optional positional tracking info
            tracking_state = self.zed_camera.get_position(self.zed_pose)
            if tracking_state == sl.POSITIONAL_TRACKING_STATE.OK:
                rotation = self.zed_pose.get_rotation_vector()
                translation = self.zed_pose.get_translation(self.py_translation)
                text_rotation = str((round(rotation[0], 2), round(rotation[1], 2), round(rotation[2], 2)))
                text_translation = str((round(translation.get()[0], 2), round(translation.get()[1], 2), round(translation.get()[2], 2)))
                pose_data = self.zed_pose.pose_data(sl.Transform())
                print("pose_data:", pose_data)

            # Convert sl.Mat to numpy array for color image
            image_ocv = self.image_zed.get_data()
            return self.depth_image_zed, image_ocv[:, :, :3]
        else:
            raise RuntimeError("No frame captured from ZED camera")

    def get_pixel_coordinates(self, x_coords: List[int], y_coords: List[int]) -> Optional[Tuple[float, float, float, float]]:
        """
        From lists of pixel coords, extract 3D points from the stored point cloud
        and compute aggregated X (mean), Y (mean), Z (median) and median distance.
        Returns (final_x, final_y, final_z, final_distance) or (None, None, None, None)
        when no valid points are available.
        """
        # Validate inputs
        if not x_coords or not y_coords or len(x_coords) != len(y_coords):
            return None, None, None, None

        all_xs: List[float] = []
        all_ys: List[float] = []
        all_zs: List[float] = []
        distances: List[float] = []

        for x, y in zip(x_coords, y_coords):
            try:
                point = self.point_cloud.get_value(int(x), int(y))
            except Exception:
                # If get_value fails for this pixel, skip it
                continue

            # The returned 'point' may be a sequence (x,y,z,rgba). Attempt to extract first 3 values.
            try:
                dx = float(point[0])
                dy = float(point[1])
                dz = float(point[2])
            except Exception:
                # Unexpected format; skip this pixel
                continue

            # Skip invalid/NaN points
            if any(math.isnan(v) for v in (dx, dy, dz)):
                continue

            distance = math.sqrt(dx * dx + dy * dy + dz * dz)
            all_xs.append(dx)
            all_ys.append(dy)
            all_zs.append(dz)
            distances.append(distance)

        count = len(all_xs)
        if count == 0:
            return None, None, None, None

        # Aggregate results: mean for X/Y, median for Z and distance
        final_x = sum(all_xs) / count
        final_y = sum(all_ys) / count
        final_z = statistics.median(all_zs)
        final_distance = statistics.median(distances)

        # REMEMBER: Positive y-axis points down in many camera coordinate systems
        print("Final x, y, z:", final_x, final_y, final_z)
        return final_x, final_y, final_z, final_distance