from typing import TYPE_CHECKING, List, Dict, Any
from datetime import datetime, timedelta
from enum import Enum
from threading import Event, Thread
import threading

import matplotlib.pyplot as plt
import tkinter as tk
import numpy as np
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
from tkinter import ttk, filedialog


if TYPE_CHECKING:
    from common.QLearning import QLearning


def validate_positive_integer(value_if_allowed):
    if value_if_allowed == "":
        return True
    try:
        value = int(value_if_allowed)
        return value > 0
    except ValueError:
        return False


class Metric:
    def __init__(self, title: str, ylabel: str, metric: str):
        self.title = title
        self.ylabel = ylabel
        self.metric = metric


class CommonMetric(Enum):
    EPISODE_REWARD = Metric("Episode Rewards", "Reward", "reward")
    EPISODE_STEPS = Metric("Steps per Episode", "Steps", "step")
    EPSILON_DECAY = Metric("Epsilon Decay", "Epsilon", "epsilon")
    EPISODE_DURATION = Metric("Episode Duration", "Duration (s)", "duration")

    @staticmethod
    def all():
        return [metric for metric in CommonMetric]


class MultiLivePlot:
    def __init__(
        self,
        metrics: List[Metric] = CommonMetric.all(),
        max_episodes: int = 1000,
        display_modes: List[str] = ["human", "rgb_array", "ansi"],
    ):
        self.tkroot = tk.Tk()
        self.tkroot.title("Q-Learning Training Dashboard")
        self.tkroot.protocol("WM_DELETE_WINDOW", self._on_close)

        # === Training state ===
        self.is_paused = False
        self.is_evaluation = False
        self.is_rendering = True
        self.max_episodes = tk.IntVar(value=max_episodes)
        self.steps_per_run = tk.IntVar(value=1)
        self.available_display_modes = display_modes
        self.display_mode = tk.StringVar(value=display_modes[0])
        self.epsilon_decay = tk.DoubleVar(value=0.99)

        self.stopped: bool = False
        self.waiting_for_stop: bool = False
        self.training_stop_event: Event = Event()
        self.training_resume_event: Event = Event()

        self._current_episode: int = None
        self._current_step: int = None
        # Duration before the last pause
        self._stored_duration: timedelta = timedelta()
        # Real datetime of start
        self._start_time: datetime = datetime.now()
        # Real time of last pause
        self._last_resume: datetime = self._start_time

        # === Layout ===
        self.setup_header()

        metrics = [
            metric.value if isinstance(metric, CommonMetric) else metric
            for metric in metrics
        ]
        self.metrics: List[Metric] = metrics
        self.setup_plot_data()
        self.setup_plot()

        self.setup_controls()

        self.canvas.draw()
        self.update_header()

    def setup_header(self):
        self.header_label = tk.Label(
            self.tkroot, text="", font=("Arial", 12), anchor="center", justify="center"
        )
        self.header_label.pack(pady=5)

    def setup_plot_data(self):
        self.data: Dict[str, List[Any]] = {m.metric: [] for m in self.metrics}
        self.episodes: List[int] = []

    def setup_plot(self):
        self.fig: plt.Figure = plt.figure(figsize=(6, 4), dpi=100)
        self.axs: List[plt.Axes] = self.fig.subplots(len(self.metrics), 1)
        self.fig.tight_layout(pad=3.0)

        self.canvas = FigureCanvasTkAgg(self.fig, master=self.tkroot)
        self.canvas.get_tk_widget().pack(pady=5)

        self.lines: List[plt.Line2D] = []
        for ax, metric in zip(self.axs, self.metrics):
            ax.set_title(metric.title)
            ax.set_xlabel("Episode")
            ax.set_ylabel(metric.ylabel)
            (line,) = ax.plot([], [], marker=".", linestyle="-")
            (line_avg,) = ax.plot([], [], color="red", linestyle="-", label="Avg")
            self.lines.extend((line, line_avg))

    def setup_controls(self):
        frame = tk.Frame(self.tkroot)
        frame.pack(pady=10)

        # === Validation ===
        self.positive_int_validation = (
            self.tkroot.register(validate_positive_integer),
            "%P",
        )

        # === Row 1: Toggles ===
        self.pause_button = tk.Button(
            frame, text="Pause", width=10, command=self.toggle_pause
        )
        self.pause_button.grid(row=0, column=0, padx=5)

        self.eval_button = tk.Button(
            frame, text="Evaluate", width=10, command=self.toggle_learning
        )
        self.eval_button.grid(row=0, column=1, padx=5)
        self.render_button = tk.Button(
            frame, text="Stop Rendering", width=10, command=self.toggle_render
        )
        self.render_button.grid(row=0, column=2, padx=5)

        # TODO: Maybe reset button back ? Not really useful
        # self.reset_button = tk.Button(frame, text="Reset", width=10, command=self.reset)
        # self.reset_button.grid(row=0, column=2, padx=5)

        # === Row 2: Single run controls ===
        tk.Label(frame, text="Run steps/episodes:").grid(
            row=1, column=0, padx=5, pady=5
        )
        self.steps_entry = tk.Entry(frame, textvariable=self.steps_per_run, width=5)
        self.steps_entry.grid(row=1, column=1, padx=5)

        self.step_button = tk.Button(frame, text="Run Step(s)", command=self.run_steps)
        self.step_button.grid(row=1, column=2, padx=5)

        self.episode_button = tk.Button(
            frame, text="Run Episode(s)", command=self.run_episodes
        )
        self.episode_button.grid(row=1, column=3, padx=5)

        # === Row 3: Settings ===
        tk.Label(frame, text="Max Episodes:").grid(row=2, column=0, padx=5, pady=5)
        self.max_episodes_entry = tk.Entry(
            frame,
            textvariable=self.max_episodes,
            width=7,
            validate="key",
            validatecommand=self.positive_int_validation,
        )
        self.max_episodes.trace_add("write", self.max_episodes_changed)

        self.max_episodes_entry.grid(row=2, column=1)

        # TODO: Allow to change the display mode
        # tk.Label(frame, text="Display Mode:").grid(row=2, column=2)
        # self.display_combo = ttk.Combobox(
        #     frame,
        #     textvariable=self.display_mode,
        #     values=self.available_display_modes,
        #     state="readonly",
        # )
        # self.display_combo.grid(row=2, column=3)
        # self.display_mode.trace_add(
        #     "write", lambda *args: self.on_display_mode_changed(self.display_mode.get())
        # )

        # === Row 4: Save/Load and Slider ===
        self.save_button = tk.Button(frame, text="Save Model", command=self.save_model)
        self.save_button.grid(row=3, column=0, padx=5, pady=10)

        self.load_button = tk.Button(frame, text="Load Model", command=self.load_model)
        self.load_button.grid(row=3, column=1, padx=5)

        # tk.Label(frame, text="Epsilon Decay:").grid(row=3, column=2, padx=5)
        # self.decay_slider = tk.Scale(
        #     frame,
        #     from_=0.90,
        #     to=0.9999,
        #     resolution=0.0001,
        #     orient=tk.HORIZONTAL,
        #     variable=self.epsilon_decay,
        #     length=150,
        # )
        # self.decay_slider.grid(row=3, column=3)
        self.update_widget_states()

    def update_header(self):
        if self.stopped or self.waiting_for_stop or not self.tkroot.winfo_exists():
            return
        header_text = (
            f"Q-Learning Training Metrics\n"
            f"Episode: {self.current_episode}, Step: {self.current_step}\n"
            f"Started at: {self.start_time.strftime('%H:%M:%S')}, Duration: {str(self.effective_duration).split('.', 1)[0]}"
        )
        self.header_label.config(text=header_text)
        if threading.current_thread() == threading.main_thread():
            self.tkroot.after(1000, self.update_header)

    def update_widget_states(self):
        if self.is_paused:
            self.save_button.config(state="normal")
            self.load_button.config(state="normal")
            self.max_episodes_entry.config(state="normal")
        else:
            self.save_button.config(state="disabled")
            self.load_button.config(state="disabled")
            self.max_episodes_entry.config(state="disabled")

    def notify_stopped(self):
        if not self.waiting_for_stop:
            return False
        self.training_stop_event.set()
        self.training_resume_event.wait()
        return True

    def reset(self):
        # Notify the trainer we are requesting a stop of the training
        def do_reset():
            self.waiting_for_stop = True
            self.stopped = True
            self.training_stop_event.wait()
            # Then reset the training state
            self.training_stop_event.clear()
            self.stopped = False
            self.waiting_for_stop = False

            # Reinitialize the plot
            self.setup_plot_data()
            self._start_time = datetime.now()
            self._stored_duration = timedelta()
            self._last_resume = self.start_time
            for i in range(len(self.lines)):
                self.lines[i].set_data([], [])
                if i % 2 == 0:
                    self.axs[i // 2].relim()
                    self.axs[i // 2].autoscale_view()
            self.canvas.draw()
            self.update_header()
            # Notify the trainer we are resuming the training
            self.training_resume_event.set()

        th = Thread(target=do_reset, daemon=True)
        th.start()

    @property
    def stored_duration(self) -> timedelta:
        return self._stored_duration

    @property
    def effective_duration(self) -> timedelta:
        effective = self.stored_duration
        if self.last_resume:
            effective += timedelta(
                seconds=(datetime.now() - self.last_resume).total_seconds()
            )
        return effective

    @property
    def start_time(self) -> datetime:
        return self._start_time

    @property
    def last_resume(self) -> datetime:
        return self._last_resume if not self.is_paused else None

    @property
    def current_episode(self):
        return self._current_episode

    @current_episode.setter
    def current_episode(self, value):
        if value == self._current_episode:
            return
        self._current_episode = value
        self.update_header()

    @property
    def current_step(self):
        return self._current_step

    @current_step.setter
    def current_step(self, value):
        if value == self._current_step:
            return
        self._current_step = value
        self.update_header()

    def set_title(self, new_title: str):
        self.tkroot.title(new_title)

    def _on_close(self, *args, **kwargs):
        self.stopped = True
        self.tkroot.quit()

    def get_qlearning(self) -> "QLearning":
        return None

    def toggle_pause(self):
        if not self.is_paused:
            self._stored_duration = self.effective_duration
        # If we are resuming, reset the last_resume datetime
        else:
            self._last_resume = datetime.now()
        self.is_paused = not self.is_paused
        self.pause_button.config(text="Resume" if self.is_paused else "Pause")
        self.update_widget_states()
        self.on_toggle_pause()

    def on_toggle_pause(self):
        return

    def toggle_learning(self):
        self.is_evaluation = not self.is_evaluation
        self.eval_button.config(text="Train" if self.is_evaluation else "Evaluate")
        self.on_toggle_learning()

    def on_toggle_learning(self):
        return

    def toggle_render(self):
        self.is_rendering = not self.is_rendering
        self.render_button.config(text="Stop Render" if self.is_rendering else "Render")

    def run_steps(self):
        self.on_run_steps(self.steps_per_run.get())

    def on_run_steps(self, nb_steps: int = 1):
        return

    def run_episodes(self):
        self.on_run_episodes(self.steps_per_run.get())

    def on_run_episodes(self, nb_episodes: int = 1):
        return

    def max_episodes_changed(self, *args):
        try:
            value = self.max_episodes.get()
            if value < 1:
                self.max_episodes.set(1)
            self.on_max_episodes_changed(self.max_episodes.get())
        except tk.TclError:
            pass

    def on_max_episodes_changed(self, max_episodes: int):
        return

    def on_display_mode_changed(self, display_mode: str):
        return

    def save_model(self):
        file_extension = self.get_qlearning().get_default_file_extension()
        if file_extension is None:
            filename = filedialog.askdirectory(
                mustexist=False, title="Select a directory"
            )
        else:
            extension_name, extension = file_extension
            filename = filedialog.asksaveasfilename(
                defaultextension=extension,
                filetypes=[(extension_name, f"*{extension}")],
            )
        if filename:
            self.get_qlearning().save_to_file(filename)
            print(f"Model saved to {filename}")

    def load_model(self):
        file_extension = self.get_qlearning().get_default_file_extension()
        if file_extension is None:
            filename = filedialog.askdirectory(
                mustexist=False, title="Select a directory"
            )
        else:
            extension_name, extension = file_extension
            filename = filedialog.askopenfilename(
                filetypes=[(extension_name, f"*{extension}"), ("All files", "*.*")]
            )
        if filename:
            self.get_qlearning().load_from_file(filename)
            print(f"Model loaded from {filename}")
            self.reset()

    def update(self, **metrics):
        if self.stopped:
            return
        self.episodes.append(len(self.episodes))

        for i, key in enumerate(self.data.keys()):
            self.data[key].append(metrics[key])
            y = self.data[key]
            self.lines[i * 2].set_data(self.episodes, y)

            window = 20
            if len(y) >= window:
                avg = np.convolve(y, np.ones(window) / window, mode="valid")
                self.lines[i * 2 + 1].set_data(self.episodes[window - 1 :], avg)
            else:
                self.lines[i * 2 + 1].set_data([], [])
            self.axs[i].relim()
            self.axs[i].autoscale_view()
        if not self.stopped:
            self.canvas.draw()

    def close(self):
        if not self.stopped:
            self.canvas.draw()
            self.fig.show()
