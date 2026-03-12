"""
SoundHandler: manages spatial sound playback for target and reference objects.

- set_reference_sound_position: moves reference sound and adjusts pitch based on distance to target.
- set_target_sound_position: moves target sound.
- set_target_distance: updates EMA for pitch (example logic).
- project_point: projects coordinates to 3D sound space.
"""
import math
import openal
from openal.al import *
from openal.alc import *
from typing import Optional, List


class SoundHandler:
    """
    Handles spatial sound playback for target and reference objects.
    """
    def __init__(self, run_type: str) -> None:
        # Load and configure target sound
        self.target_sound = openal.oalOpen("Sound_effects/high_bounce_with_silence.wav")
        self.target_sound.set(AL_ROLLOFF_FACTOR, 1)
        self.target_sound.set(AL_REFERENCE_DISTANCE, 0.1)
        self.target_sound.set(AL_MAX_DISTANCE, 1.7)
        if run_type == "silent":
            self.target_sound.set(AL_GAIN, 0)
        self.target_sound.set_looping(True)
        self.target_sound.set_pitch(1)
        self.target_sound.set_position([0, 0, 0])
        
        # Load and configure hand/reference sound
        self.hand_sound = openal.oalOpen("Sound_effects/zap_with_silence.wav")
        self.hand_sound.set(AL_ROLLOFF_FACTOR, 1)
        self.hand_sound.set(AL_REFERENCE_DISTANCE, 0.1)
        self.hand_sound.set(AL_MAX_DISTANCE, 1.7)
        if run_type == "silent" or run_type == "just_target":
            self.hand_sound.set(AL_GAIN, 0)
        self.hand_sound.set_looping(True)
        self.hand_sound.set_pitch(1)
        self.hand_sound.set_position([0, 0, 0])
        
        # Listener position and distance model
        self.listener = openal.Listener()
        self.listener.set_position([0, -0.08, -0.03])
        alDistanceModel(AL_LINEAR_DISTANCE_CLAMPED)
        
        # Last known positions
        self.last_ref_position: Optional[List[float]] = None
        self.last_target_position: Optional[List[float]] = None

        # Exponential moving average for pitch
        self.ema: float = 0

    def set_reference_sound_position(self, position: List[float]) -> Optional[float]:
        """
        Move reference sound to the given position and adjust pitch based on distance to target.
        Returns absolute distance to target if available.
        """
        self.last_ref_position = position
        self.hand_sound.set_position(position)
        if self.hand_sound.get_state() != AL_PLAYING:
            self.hand_sound.play()
        
        if self.last_target_position is not None:
            # Set pitch based on distance to target
            absolute_distance = math.sqrt(
                (self.last_target_position[0] - position[0]) ** 2 +
                (self.last_target_position[1] - position[1]) ** 2 +
                (self.last_target_position[2] - position[2]) ** 2
            )
            distance = min(1.5, absolute_distance)
            print("distance to target: ", distance)
            self.hand_sound.set_pitch(3 - (distance * 1.333))
            return absolute_distance
        else:
            return None

    def pause_reference_sound(self) -> None:
        """Pause reference sound playback."""
        self.hand_sound.pause()
    
    def set_target_sound_position(self, position: List[float]) -> None:
        """Move target sound to the given position and play if not already playing."""
        self.last_target_position = position
        self.target_sound.set_position(position)
        if self.target_sound.get_state() != AL_PLAYING:
            self.target_sound.play()
    
    def set_target_distance(self, distance: float) -> None:
        """
        Update EMA for pitch based on target distance (example logic).
        """
        print("distance ", distance)
        self.ema = self.ema + 0.2 * ((1 + distance) - self.ema)
        print("ema ", self.ema)
        # Example: self.target_sound.set_pitch(self.ema)

    def pause_target_sound(self) -> None:
        """Pause target sound playback."""
        self.target_sound.pause()
    
    def project_point(self, x: float, y: float, z: float) -> List[float]:
        """
        Project a point to 3D sound space (invert y for coordinate system).
        Returns [x, -y, z].
        """
        x = x
        y = -y
        z = z
        return [x, y, z]