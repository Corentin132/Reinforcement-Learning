from typing import TYPE_CHECKING, Optional, Deque, Tuple, Any
import os
import random
from collections import deque

import numpy as np
import tensorflow as tf
from gymnasium import Env

from common.QLearning import QLearning


if TYPE_CHECKING:
    from keras._tf_keras.keras.models import Sequential, load_model
    from keras._tf_keras.keras.layers import Dense, Input
    from keras._tf_keras.keras.optimizers import Adam
    from keras._tf_keras.keras.losses import MeanSquaredError

    EnvironmentStep = Tuple[Any, Any, Any, int, bool]
    Memory = Deque[EnvironmentStep]
else:
    from keras.models import Sequential, load_model
    from keras.layers import Dense, Input
    from keras.optimizers import Adam
    from keras.losses import MeanSquaredError

# Disable TensorFlow logging
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"
tf.config.run_functions_eagerly(True)


class DQLAgentDiscreteAction(QLearning):
    """Deep QLearning Agent implementation. This agent uses a neural network to approximate the Q-values.
    It is made for environments with discrete action spaces and flat continuous state spaces.
    """

    def __init__(self, env: Env, batch_size: int = 100, memory: int = 1000, **kwargs):
        super().__init__(env=env, **kwargs)

        # a list with 1000 memory, if it becomes full first inputs will be deleted
        self.memory: Memory = deque(maxlen=memory)
        self.batch_size = batch_size
        self.model: Sequential = self.build_model()

    def build_model(self):
        # neural network for deep Q learning
        model = Sequential()
        model.add(Input(shape=(self.state_size,)))
        model.add(Dense(24, activation="tanh"))
        model.add(Dense(self.action_size, activation="linear"))
        model.compile(
            loss=MeanSquaredError(), optimizer=Adam(learning_rate=self.learning_rate)
        )
        return model

    def remember(
        self,
        from_state: Any,
        to_state: Any,
        with_action: Any,
        reward: float,
        done: bool,
    ):
        self.memory.append((from_state, to_state, with_action, reward, done))

    def do_get_state_action(self, state: Any) -> Any:
        # We need to reshape the state to be able to predict since predict takes an array in shape (batch_size, state_size)
        state = state.reshape([1, self.state_size])
        act_values = self.model(state, training=False)[0].numpy()
        return np.argmax(act_values[0])

    def end_step(self, batch_size: Optional[int] = None):
        if batch_size is None:
            batch_size = self.batch_size
        if len(self.memory) < batch_size:
            return

        # Takes a random minibatch from the memory
        minibatch = random.sample(self.memory, batch_size)

        # Extract states and next_states from the minibatch
        states, next_states, actions, rewards, dones = map(np.array, zip(*minibatch))

        # Predict Q-values for current states and next states in one go
        q_values = self.model.predict(states, verbose=0)
        next_q_values = self.model.predict(next_states, verbose=0)

        # Compute target QValues
        for i in range(batch_size):
            if dones[i]:  # If the episode ended, the target is just the reward
                target = rewards[i]
            else:
                target = rewards[i] + self.discount_factor * np.max(next_q_values[i])

            q_values[i][actions[i]] = target  # Update only the chosen action

        # Train the model using the whole batch
        self.model.fit(states, q_values, verbose=0)

    def get_default_file_extension(self) -> Tuple[str, str]:
        return ("Keras Model", ".keras")

    def save_to_file(self, filename: str):
        self.model.save(filename)

    def load_from_file(self, filename: str):
        self.model = load_model(
            filename, custom_objects={"mse": MeanSquaredError()}, compile=False
        )
        self.model.compile(
            optimizer=Adam(learning_rate=self.learning_rate), loss=MeanSquaredError()
        )
        self.memory.clear()
