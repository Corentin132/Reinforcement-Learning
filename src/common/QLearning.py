from typing import Optional, Tuple, Any
import random
from abc import ABC, abstractmethod

import numpy as np
from gymnasium import Env, Space
from gymnasium.spaces import Discrete, Box


class QLearning(ABC):
    def __init__(
        self,
        state_space: Optional[Space] = None,
        action_space: Optional[Space] = None,
        env: Optional[Env] = None,
        **hyperparameters: Optional[dict]
    ):
        # Environment
        self.env: Optional[Env] = env
        self._state_space: Optional[Space] = state_space
        self._action_space: Optional[Space] = action_space
        if not (self.state_space and self.action_space):
            raise ValueError(
                "You need to provide either the state_space and action_space or the environment"
            )

        # Hyperparameters
        self.epsilon = hyperparameters.pop("epsilon", 0)
        self.min_epsilon = hyperparameters.pop("min_epsilon", 0.01)
        self.epsilon_decay_rate = hyperparameters.pop("epsilon_decay_rate", 0.99)
        self.learning_rate = hyperparameters.pop("learning_rate", 0.1)
        self.discount_factor = hyperparameters.pop("discount_factor", 0.90)

        # State
        self.learning: bool = True

    @property
    def state_space(self) -> Space:
        if self._state_space:
            return self._state_space
        if self.env:
            return self.env.observation_space
        return None

    @state_space.setter
    def state_space(self, value: Space):
        self._state_space = value

    @property
    def state_size(self) -> int:
        if not self.state_space:
            raise ValueError("You need to provide the state_space")
        return self.space_size(self.state_space)

    @property
    def action_space(self) -> Space:
        if self._action_space:
            return self._action_space
        if self.env:
            return self.env.action_space
        return None

    @action_space.setter
    def action_space(self, value: Space):
        self._action_space = value

    @property
    def action_size(self) -> int:
        if not self.action_space:
            raise ValueError("You need to provide the action_space")
        return self.space_size(self.action_space)

    @property
    def action_bound_low(self) -> float:
        """The maximum action value."""
        if not isinstance(self.action_space, Box):
            raise ValueError("Action space is not a Box space")
        return self.action_space.low[0]

    @property
    def action_bound_high(self) -> float:
        """The maximum action value."""
        if not isinstance(self.action_space, Box):
            raise ValueError("Action space is not a Box space")
        return self.action_space.high[0]

    def space_size(self, space: Space) -> int:
        if isinstance(space, Discrete):
            return space.n
        elif isinstance(space, Box):
            return np.prod(space.shape)
        else:
            raise NotImplementedError(
                "Only Discrete and Box action spaces are supported"
            )

    def apply_decay(self):
        if self.epsilon:
            self.epsilon = max(self.min_epsilon, self.epsilon * self.epsilon_decay_rate)

    @abstractmethod
    def do_get_state_action(self, state: Any) -> Any:
        return

    def get_state_action(self, state: Any) -> int:
        use_random = self.learning and (random.uniform(0, 1) < self.epsilon)

        if use_random:
            action = self.action_space.sample()
        else:
            action = self.do_get_state_action(state)
        return action

    @abstractmethod
    def remember(
        self,
        from_state: Any,
        to_state: Any,
        with_action: Any,
        reward: float,
        done: bool,
    ):
        return

    def end_step(self, *args, **kwargs):
        return

    def end_episode(self, *args, **kwargs):
        return

    @abstractmethod
    def get_default_file_extension(self) -> Tuple[str, str]:
        raise NotImplementedError("You need to implement this method in your subclass")

    @abstractmethod
    def save_to_file(self, filename: str):
        raise NotImplementedError("You need to implement this method in your subclass")

    @abstractmethod
    def load_from_file(self, filename: str):
        raise NotImplementedError("You need to implement this method in your subclass")
