"""
Main application entrypoint: orchestrates camera, detection, sound, hand-tracking,
GUI and data logging. This script expects updated wrapper APIs:
- HandTracker.create_model()
- HandTracker.detect_async(...)
"""

import cv2
import torch
import time
import numpy as np
import tkinter as tk
import statistics
import sys
from typing import Optional

from openal import oalQuit
import sounddevice as sd
from scipy.io.wavfile import read

from Utils import GlobalStates

# Own functions/classes imports
from DepthCamera import DepthCameraRealSense
from DepthCameraZed import DepthCameraZed
from ObjectDetection import ObjectDetection
from SoundHandler import SoundHandler
from HandTracking import HandTracker
from Utils import GlobalInterruptTimer
from MainWindow import MainWindow
from DataLogger import DataLogger
from PermutationHandler import PermutationHandler


def main() -> None:
    # Ensure resources are defined for cleanup even if initialization fails
    depthCamera: Optional[object] = None
    soundHandler: Optional[object] = None
    handTracker: Optional[object] = None

    try:
        try:
            run_type = sys.argv[1]
        except IndexError:
            run_type = "normal"

        print(torch.cuda.is_available())


        # Helper classes for recording information and passing information between modules
        main_data_logger = DataLogger()
        global_states = GlobalStates()
        per_handler = PermutationHandler()

        # Set up tkinter and bind key presses to appropriate function
        app = tk.Tk()
        main_window = MainWindow(per_handler, master = app, data_logger=main_data_logger, global_states=global_states)
        main_window.bind("<Key>", main_window.key_press)
        app.withdraw()


        # Interfaces for handling Sound Location, Depth Camera, Object Detection, Hand Detection
        soundHandler = SoundHandler(run_type)
        depthCamera = DepthCameraZed(None)
        objectDetection = ObjectDetection("YOLOv11") # or "Faster_RCNN"
        handTracker = HandTracker()

        # Global timer that is needed for some QOL functionality
        globalTimer = GlobalInterruptTimer(soundHandler)

        # Start necessary processes for main loop
        handTracker.create_model()                # updated method name
        try:
            depthCamera.start_streaming() # Not needed for ZED 2i (may be a no-op)
        except Exception:
            # Some camera wrappers open on construction; ignore non-fatal failures
            pass

        first_testing_frame = True  # ensure defined before loop
        frame_number = 0
        while True:
            frame_number += 1
            # Capture the video frame by frame
            try:
                depth, frame = depthCamera.read_frame()
                frame_found = True
            except Exception as e:
                # Log briefly and continue the loop; camera read failed
                print(e)
                depth, frame = None, None
                frame_found = False
                continue

            if global_states.detection_on and frame_found:
                if first_testing_frame:
                    first_testing_frame = False
                    # Read and play TTS WAV; use read() without binary-mode arg
                    (fs1, x) = read(f'object_sounds/{global_states.object_for_detection_name}_tts.wav')
                    sd.play(x, fs1)
                    sd.wait()
                    # Set up data collection here
                    main_data_logger.start_timer()

                # Set up position recording for target and reference
                target_mid_point = None
                ref_mid_point = None

                frame = frame.astype(np.uint8)

                # Get hand positions (use updated method name)
                handTracker.detect_async(cv2.cvtColor(frame, cv2.COLOR_RGB2BGR), frame_number)

                # Get bounding box from frame
                detect_result = objectDetection.evaluate_frame(frame)
                frame = detect_result[0].plot()

                target_result = objectDetection.get_first_class_detection(detect_result[0].boxes,
                                                                        global_states.object_for_detection)

                if target_result is not None:
                    
                    main_data_logger.object_detected_time()

                    # Calculate 3-d coordinates for the object.
                    x_list = np.random.randint(low=target_result[0].cpu().item(),
                                            high=target_result[2].cpu().item(),
                                            size=10, dtype=np.int16).tolist()
                    y_list = np.random.randint(low=target_result[1].cpu().item(),
                                            high=target_result[3].cpu().item(),
                                            size=10, dtype=np.int16).tolist()
                    x, y, z, distance = depthCamera.get_pixel_coordinates(x_list, y_list)

                    # If detected object is not fully occluded in the depth map
                    if x is not None:
                        target_mid_point = soundHandler.project_point(x, y, z)
                        soundHandler.set_target_sound_position(target_mid_point)
                        soundHandler.set_target_distance(distance)


                        # Global target timer reset as target is detected
                        globalTimer.reset_target_timer()
                else:
                    globalTimer.check_target_timer()

                frame = np.array(frame)
                
                # Detect hand from image. Only one detected
                hand_results = handTracker.get_results()
                if hand_results is not None and len(getattr(hand_results, "hand_landmarks", [])) > 0:
                    for hand_index in range(len(hand_results.hand_landmarks)):
                        hand = hand_results.hand_landmarks[hand_index]
                        hand_base = hand[8]
                        x_hands = []
                        y_hands = []
                        for hand_point in hand:
                            # Get all hand points that are inside the frame
                            if 0 <= int(hand_point.x*frame.shape[1]) < frame.shape[1] and 0 <= int(hand_point.y*frame.shape[0]) < frame.shape[0]:
                                x_hands.append(int(hand_point.x*frame.shape[1]))
                                y_hands.append(int(hand_point.y*frame.shape[0]))

                        # Get center hand point
                        x, y, z, distance = depthCamera.get_pixel_coordinates(x_hands, y_hands)

                        # If detected hand is not fully occluded in the depth map
                        if x is not None:
                            ref_mid_point = soundHandler.project_point(x, y, z)
                            soundHandler.set_reference_sound_position(ref_mid_point)

                            # Mark red with red dot in visualization
                            frame = cv2.circle(frame, (int(statistics.mean(x_hands)),
                                                    int(statistics.mean(y_hands))),
                                                    radius=5, color=(0, 0, 255),
                                                    thickness=-1)
                else:
                    soundHandler.pause_reference_sound()
            
                # Show images
                cv2.namedWindow('RealSense', cv2.WINDOW_AUTOSIZE)
                cv2.imshow('RealSense', frame)

                main_data_logger.record_target_position(target_mid_point, frame_number)
                main_data_logger.record_ref_position(ref_mid_point, frame_number)
            else:
                first_testing_frame = True
                soundHandler.pause_reference_sound()
                soundHandler.pause_target_sound()


            # the 'q' button is set as the quitting button
            if cv2.waitKey(1) & 0xFF == ord('q'): 
                break

            app.update_idletasks()
            app.update()
        
        # After the loop release the cap object
        try:
            if depthCamera is not None:
                depthCamera.stop_streaming()
        except Exception:
            pass
        # Destroy all the windows 
        cv2.destroyAllWindows()
        oalQuit()
    except Exception:
        # Ensure resources are cleaned up on unexpected errors
        try:
            if depthCamera is not None:
                depthCamera.stop_streaming()
        except Exception:
            pass
        try:
            cv2.destroyAllWindows()
        except Exception:
            pass
        oalQuit()

if __name__ == "__main__":
    main()