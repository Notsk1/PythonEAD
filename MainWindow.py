"""
MainWindow: Tkinter UI for configuring and controlling data collection runs.

Improvements:
- Type hints and docstrings.
- Store table labels in a 2D list (self.table_labels) instead of reusing a single attribute.
- Clear previous table widgets when creating a new layout.
- Validate permutation selection when creating a new configuration.
"""
from __future__ import annotations
import tkinter as tk
from typing import Any, Optional, Sequence
from Utils import object_options
import random


class MainWindow(tk.Toplevel):
    """
    Top-level window controlling experiment parameters and run lifecycle.

    Expects a permutation_handler with methods get_three/get_five/get_seven/get_nine
    returning (permutation_list, permutation_index).
    """
    
    def __init__(self, permutation_handler: Any, master: Optional[tk.Widget] = None,
                 data_logger: Optional[Any] = None, global_states: Optional[Any] = None) -> None:
        tk.Toplevel.__init__(self, master)
        self.geometry("500x300")
        self.title("Data collection tool")

        # External helpers / state
        self.data_logger = data_logger
        self.global_states = global_states
        self.permutation_handler = permutation_handler

        # Store table labels as a 2D list for easy updates
        self.table_labels: list[list[tk.Label]] = []

        # Build UI
        self.create_buttons()
        self.create_name_field()
        self.create_object_field()
        self.create_item_layout()
        self.create_permutation_field()

    def create_buttons(self) -> None:
        """Create Start/End/Config buttons and their initial states."""
        self.button_frame = tk.Frame(self, width=10, height=6)
        self.button_frame.grid(row=2, column=1, sticky="nsew")

        self.start_button = tk.Button(self.button_frame, text="Start", command=self.start_button_press, width=5, height=3)
        self.start_button.grid(row=0, column=0, sticky="nsew")

        self.end_button = tk.Button(self.button_frame, text="End", command=self.end_button_press, width=5, height=3)
        self.end_button.grid(row=0, column=1, sticky="nsew")
        self.end_button.config(state="disabled")

        self.config_button = tk.Button(self.button_frame, text="Config", command=self.new_config_pressed, width=5, height=3)
        self.config_button.grid(row=1, column=0, sticky="nsew")
    
    def create_name_field(self, text: str = "Test subject name:") -> None:
        """Create entry for subject name."""
        self.name_label = tk.Label(self, text=text, bg="lightgrey")
        self.name_label.grid(row=0, column=0, sticky="nsew")

        self.name_entry = tk.Entry(self, bd=3)
        self.name_entry.grid(row=0, column=1, sticky="nsew")

    def create_object_field(self, text: str = "Current object(ive):") -> None:
        """Create dropdown to select current target object."""
        self.object_label = tk.Label(self, text=text, bg="lightgrey")
        self.object_label.grid(row=1, column=0, sticky="nsew")

        self.current_object = tk.StringVar()
        self.current_object.set("bottle")
        self.object_entry = tk.OptionMenu(self, self.current_object, *[*object_options])
        self.object_entry.grid(row=1, column=1, sticky="nsew")
    
    def create_item_layout(self, permutation: Optional[Sequence[str]] = None) -> None:
        """
        Create or refresh the 3x5 table layout. If permutation is provided,
        populate labels with permutation entries; otherwise use indices.
        """
        # Clear previous frame and labels if present
        if hasattr(self, "table_frame"):
            try:
                self.table_frame.destroy()
            except Exception:
                pass
        self.table_labels = []

        frame_width = 25
        frame_height = 15
        self.table_frame = tk.Frame(self, width=frame_width, height=frame_height)
        self.table_frame.grid(row=2, column=0, sticky="nsew")

        table_grid_width = int(frame_width / 5)
        table_grid_height = int(frame_height / 3)

        for i in range(3):
            row_labels: list[tk.Label] = []
            for j in range(5):
                if permutation is None:
                    text = f"{i}_{j}"
                else:
                    # Safe indexing: if permutation shorter than expected, fallback to index
                    idx = i*5 + j
                    text = f"{permutation[idx]}" if idx < len(permutation) else f"{i}_{j}"
                lbl = tk.Label(self.table_frame, text=text, width=table_grid_width, height=table_grid_height)
                lbl.grid(row=i, column=j, sticky="nsew")
                row_labels.append(lbl)
            self.table_labels.append(row_labels)
    
    def create_permutation_field(self, text: str = "Permutation chooser:") -> None:
        """Create dropdown to pick a permutation size."""
        self.permutation_label = tk.Label(self, text=text, bg="lightgrey")
        self.permutation_label.grid(row=1, column=2, sticky="nsew")

        self.current_permutation = tk.StringVar()
        self.current_permutation.set("three")
        self.permutation_entry = tk.OptionMenu(self, self.current_permutation, *["three", "five", "seven", "nine"])
        self.permutation_entry.grid(row=1, column=3, sticky="nsew")


    def end_button_press(self) -> None:
        """Save run data and re-enable configuration controls."""
        self.data_logger.save_data()
        self.start_button.config(state="normal")
        self.object_entry.config(state="normal")
        self.config_button.config(state="normal")
        self.end_button.config(state="disabled")
        self.global_states.detection_on = False

    def start_button_press(self) -> None:
        """Start a test run: validate name, configure DataLogger, and disable edit controls."""
        if self.name_entry.get() == "":
            print("Can't start detection without a subject name")
            return

        self.data_logger.current_object = self.current_object.get()
        self.data_logger.subject_id = self.name_entry.get()
        self.data_logger.object_idx_per_permutation += 1

        self.global_states.object_for_detection_name = self.current_object.get()
        self.global_states.object_for_detection = object_options[self.current_object.get()]

        self.name_entry.config(state="disabled")
        self.object_entry.config(state="disabled")
        self.config_button.config(state="disabled")
        self.start_button.config(state="disabled")

        self.end_button.config(state="normal")

        self.data_logger.start_timer()
        self.global_states.detection_on = True
    
    def new_config_pressed(self) -> None:
        """Create a new permutation-based configuration and update the table layout."""
        self.data_logger.object_idx_per_permutation = 0
        perm_choice = self.current_permutation.get() if hasattr(self, "current_permutation") else "three"

        # Map choice to permutation provider method; validate handler presence
        ph = self.permutation_handler
        if not ph:
            return
        if perm_choice == "three":
            permutation, per_index = ph.get_three()
        elif perm_choice == "five":
            permutation, per_index = ph.get_five()
        elif perm_choice == "seven":
            permutation, per_index = ph.get_seven()
        else:
            permutation, per_index = ph.get_nine()

        self.create_item_layout(permutation)
        self.data_logger.current_permutation = perm_choice
        self.data_logger.current_permutation_index = per_index


    # Event handlers:
    def key_press(self, event: tk.Event) -> None:
        """Keyboard shortcuts: '1' to start with a random object, '2' to end run."""
        if event.char == "1":
            if self.object_entry["state"] == "normal":
                self.current_object.set(random.choice(list(object_options.keys())))
                self.start_button_press()
            return
        elif event.char == "2":
            if self.object_entry["state"] == "disabled":
                self.end_button_press()
            return
        else:
            return