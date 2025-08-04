from typing import TYPE_CHECKING, Any, Generic, Optional, TypeVar
from tqdm import tqdm
import time
import threading
import matplotlib.pyplot as plt

from common import QLearning
from common.plot.LivePlot import MultiLivePlot, CommonMetric


QLearningImplementation = TypeVar("QLearningImplementation", bound=QLearning)


class Trainer(Generic[QLearningImplementation]):
    def __init__(self, qlearning: QLearningImplementation, render: bool = True):
        self.qlearning: QLearningImplementation = qlearning
        self.render = render

        # Train related variables
        self.training_max_episodes: int = None
        self.training_pbar = None
        self.current_episode: int = 0
        self.episode_reward: float = 0
        self.episode_step: int = 0
        self.last_action: Any = None
        self.current_state: Any = None

        # Controller related variables
        self.training: bool = True
        self.paused: bool = False
        self.pause_at_episode: Optional[int] = None
        self.pause_at_step: Optional[int] = None

        # Plotting related variables
        self.plot = None
        self._name: str = "QLearning Trainer"

    @property
    def env(self):
        return self.qlearning.env

    @property
    def name(self):
        return self._name

    @name.setter
    def name(self, value):
        self._name = value
        if self.plot:
            self.plot.set_title(value)

    def reset_episode(self):
        self.current_state, _info = self.env.reset()
        self.episode_reward = 0
        self.episode_step = 0
        self.last_action = None
        self.pause_at_step = None
        self.render_environment()

    def render_environment(self):
        if self.render:
            self.env.render()

    def pick_action(self):
        self.last_action = self.qlearning.get_state_action(self.current_state)

    def train_interactive_gui(self, episodes: int = 50):
        def on_toggle_pause():
            self.paused = not self.paused

        def on_toggle_learning():
            self.training = not self.training
            self.qlearning.learning = self.training

        def on_max_episodes_change(n: int):
            if n != self.training_max_episodes:
                self.training_max_episodes = n
                self.training_pbar.total = n
                self.training_pbar.refresh()

        env = self.env
        while hasattr(env, "env"):
            env = env.env
        env_render = env.render

        def env_render_control():
            if self.plot.is_rendering:
                env_render()

        env.render = env_render_control

        self.plot = MultiLivePlot(
            metrics=[CommonMetric.EPISODE_REWARD, CommonMetric.EPISODE_DURATION],
            max_episodes=episodes,
            display_modes=self.env.metadata["render_modes"],
        )
        self.plot.on_toggle_pause = on_toggle_pause
        self.plot.on_toggle_learning = on_toggle_learning
        self.plot.on_run_steps = lambda n: self.next_steps(n)
        self.plot.on_run_episodes = lambda n: self.next_episodes(n)
        self.plot.on_max_episodes_changed = on_max_episodes_change
        self.plot.get_qlearning = lambda: self.qlearning
        self.plot.set_title(self._name)

        th = threading.Thread(target=self.train, args=(episodes,), daemon=True)
        th.start()
        self.plot.tkroot.mainloop()
        th.join()
        self.plot.tkroot.destroy()
        self.plot = None

    def train(self, episodes: int = 50):
        self.training_max_episodes = episodes
        self.training_pbar = tqdm(total=self.training_max_episodes, desc="Training")
        i = 0
        while i < self.training_max_episodes:
            self.run_episode()
            self.current_episode += 1
            if self.plot and self.plot.stopped:
                break
            i += 1
            self.training_pbar.update(1)
        if self.plot and self.plot.notify_stopped():
            self.current_episode = 0
            self.train(self.training_max_episodes)

    def run_episode(self):
        self.reset_episode()
        self.on_episode_start()
        start = time.time()
        duration = 0

        if self.plot:
            self.plot.current_episode = self.current_episode
        while not (self.plot and self.plot.stopped):
            self.check_pause()
            while self.paused:
                if start:
                    duration = time.time() - start
                    start = None
                self.render_environment()
                time.sleep(0.3)
                if not self.paused:
                    start = time.time()
                if self.plot and self.plot.stopped:
                    start = time.time()
                    break
            self.episode_step += 1

            # Select the next action, stored in self.last_action
            self.pick_action()

            # Execute the action and get the resulting state
            step_output = self.env.step(self.last_action)
            new_state, reward, terminated, _truncated, _info = (
                self.preprocess_env_step_result(step_output)
            )

            # Update the Q Learning algorithm
            if self.training:
                self.qlearning.remember(
                    self.current_state,
                    new_state,
                    self.last_action,
                    reward,
                    terminated,
                )
                self.qlearning.apply_decay()
                self.qlearning.end_step()

            # Render the environment and update the current state
            self.render_environment()
            self.current_state = new_state
            self.episode_reward += reward
            self.on_episode_step_end()

            if self.plot:
                self.plot.current_step = self.episode_step

            if terminated or _truncated:
                self.on_episode_end()
                self.qlearning.end_episode()
                if self.pause_at_step is not None:
                    self.pause_at_step = None
                    self.pause_at_episode = self.current_episode + 1
                break
        if self.plot:
            self.plot.update(
                reward=self.episode_reward,
                step=self.episode_step,
                epsilon=self.qlearning.epsilon,
                duration=time.time() - start + duration,
            )

    def preprocess_env_step_result(self, step_output):
        """Implement this method to preprocess the environment step result, otherwise it will return the same values"""
        return step_output

    def on_episode_start(self):
        return

    def on_episode_step_end(self):
        return

    def on_episode_end(self):
        print(
            f"Episode {self.current_episode} finished after {self.episode_step} timesteps: reward {self.episode_reward}"
        )

    def check_pause(self):
        if self.paused:
            return True
        if (
            self.pause_at_episode is not None
            and self.pause_at_episode == self.current_episode
        ):
            self.pause_at_episode = None
            self.paused = True
        elif self.pause_at_step is not None and self.pause_at_step == self.episode_step:
            self.pause_at_step = None
            self.paused = True
        return self.paused

    def resume(self):
        self.paused = False

    def next_steps(self, n: int = 1):
        self.pause_at_step = self.episode_step + n
        self.resume()

    def next_episodes(self, n: int = 1):
        self.pause_at_episode = self.current_episode + n
        self.resume()
