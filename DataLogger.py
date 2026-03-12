"""
DataLogger: records test run metadata and positions, and saves to JSON.

- save_data: saves run data to ./collected_data/{subject}_{timestamp}.json.
- start_timer/object_detected_time: timing helpers.
- record_target_position/record_ref_position: store positions per frame.
"""
import time
import json
from pathlib import Path
from typing import Optional, List, Any

class DataLogger:
    """
    Data logger to record multiple properties of the tests.
    Usage:
      logger = DataLogger()
      logger.subject_id = "subj1"
      logger.start_timer()
      ...
      logger.save_data()
    """
    def __init__(self) -> None:
        # Basic metadata
        self.subject_id: Optional[str] = None
        self.start_time: Optional[int] = None  # ns timestamp from time.time_ns()
        self.table_permutation: Optional[Any] = None
        self.definition_to_detection_time: Optional[int] = None  # ns elapsed to detection

        # Current test object state
        self.current_object: Optional[str] = None
        self.object_uptime: Optional[int] = None

        # Permutation bookkeeping
        self.current_permutation: Optional[Any] = None
        self.current_permutation_index: Optional[int] = None
        self.object_idx_per_permutation: int = 0

        # Lists for recorded target/ref positions: [x_list, y_list, z_list, frame_list]
        self.target_list: List[List[Optional[float]]] = [[], [], [], []]
        self.ref_list: List[List[Optional[float]]] = [[], [], [], []]
    
    def save_data(self) -> None:
        """
        Save the collected data to ./collected_data/{subject}_{timestamp}.json.
        If start_time is None, nothing is saved. After saving, internal state is reset
        for the next run.
        """
        if self.start_time is None:
            return

        final_time = time.time_ns() - self.start_time

        saved_data_dict = {
            "subj_name": self.subject_id,
            "tested_object": self.current_object,
            "table_permutation": self.table_permutation,
            "time_taken_ns": final_time,
            "time_to_detect_ns": self.definition_to_detection_time,
            "permutation": self.current_permutation,
            "permutation_idx": self.current_permutation_index,
            "object_per_permutation": self.object_idx_per_permutation,
            "target_frames": self.target_list[3],
            "target_x": self.target_list[0],
            "target_y": self.target_list[1],
            "target_z": self.target_list[2],
            "ref_frames": self.ref_list[3],
            "ref_x": self.ref_list[0],
            "ref_y": self.ref_list[1],
            "ref_z": self.ref_list[2],
        }

        # Ensure output directory exists
        out_dir = Path("./collected_data")
        out_dir.mkdir(parents=True, exist_ok=True)

        subj = (self.subject_id or "unknown").replace(" ", "_")
        timestamp = f"{time.time():.3f}"
        out_path = out_dir / f"{subj}_{timestamp}.json"

        # Write JSON with UTF-8 encoding and readable formatting
        with out_path.open("w", encoding="utf-8") as fp:
            json.dump(saved_data_dict, fp, ensure_ascii=False, indent=2)

        # Reset state ready for next object/run
        self._reset()

    def _reset(self) -> None:
        """Reset runtime-specific fields between saved runs."""
        self.start_time = None
        self.definition_to_detection_time = None
        self.target_list = [[], [], [], []]
        self.ref_list = [[], [], [], []]
        # Note: subject_id and permutation bookkeeping intentionally preserved

    def start_timer(self) -> None:
        """Start or restart the run timer (records time.time_ns())."""
        self.start_time = time.time_ns()
        print("timer started")

    def object_detected_time(self) -> None:
        """
        Record the time from start to object detection, only once per run.
        Subsequent calls during the same run will be ignored.
        """
        if self.start_time is None:
            return
        if self.definition_to_detection_time is not None:
            return
        self.definition_to_detection_time = time.time_ns() - self.start_time
        
    def record_target_position(self, position: Optional[List[float]], frame: int) -> None:
        """
        Record a target position (x,y,z) for a given frame. If position is None,
        None placeholders are stored for x,y,z.
        """
        if position is not None:
            self.target_list[0].append(position[0])
            self.target_list[1].append(position[1])
            self.target_list[2].append(position[2])
            self.target_list[3].append(frame)
        else:
            self.target_list[0].append(None)
            self.target_list[1].append(None)
            self.target_list[2].append(None)
            self.target_list[3].append(frame)

    def record_ref_position(self, position: Optional[List[float]], frame: int) -> None:
        """
        Record a reference position (x,y,z) for a given frame. If position is None,
        None placeholders are stored for x,y,z.
        """
        if position is not None:
            self.ref_list[0].append(position[0])
            self.ref_list[1].append(position[1])
            self.ref_list[2].append(position[2])
            self.ref_list[3].append(frame)
        else:
            self.ref_list[0].append(None)
            self.ref_list[1].append(None)
            self.ref_list[2].append(None)
            self.ref_list[3].append(frame)