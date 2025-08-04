from typing import Optional, Tuple

import numpy as np
from gymnasium import Env

from common.QLearning import QLearning


class QTableDiscrete(QLearning):
    """QTabel implementation for discrete state and action spaces."""

    def __init__(self, env: Optional[Env] = None, **kwargs: Optional[dict]):
        super().__init__(env=env, **kwargs)
        # Q-Table
        self.table = np.zeros((self.state_size, self.action_size))

    def do_get_state_action(self, state: int) -> int:
        action = np.random.choice(
            np.where(self.table[state] == np.max(self.table[state]))[0]
        )
        return action

    def set_action_qvalue(self, state: int, action: int, qvalue: float):
        self.table[state, action] = qvalue

    def remember(
        self,
        from_state: int,
        to_state: int,
        with_action: int,
        reward: float,
        done: bool,
    ):
        self.table[from_state, with_action] += self.learning_rate * (
            reward
            + self.discount_factor * np.max(self.table[to_state, :])
            - self.table[from_state, with_action]
        )

    def get_default_file_extension(self) -> Tuple[str, str]:
        return ("Numpy array", ".npy")

    def save_to_file(self, filename: str):
        np.save(filename, self.table)

    def load_from_file(self, filename: str):
        self.table = np.load(filename)
