from typing import TYPE_CHECKING, Optional, Deque, Tuple, Any
import os
import random
from collections import deque

import numpy as np
import tensorflow as tf
from gymnasium import Env

from common.QLearning import QLearning


if TYPE_CHECKING:
    from keras._tf_keras.keras.models import Model, load_model
    from keras._tf_keras.keras.layers import Dense, Concatenate, Input, Layer
    from keras._tf_keras.keras.optimizers import Adam
    from keras._tf_keras.keras.losses import MeanSquaredError
    from keras._tf_keras.keras.saving import register_keras_serializable

    EnvironmentStep = Tuple[Any, Any, Any, int, bool]
    Memory = Deque[EnvironmentStep]
else:
    from keras.models import Model, load_model
    from keras.layers import Dense, Concatenate, Input, Layer
    from keras.optimizers import Adam
    from keras.losses import MeanSquaredError
    from keras.saving import register_keras_serializable

# Disable TensorFlow logging
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"
# tf.config.run_functions_eagerly(True)


THETA = 0.15
DT = 1e-1


@register_keras_serializable()
class ActionScalingLayer(Layer):
    def __init__(self, scale, **kwargs):
        super().__init__(**kwargs)
        self.scale = scale

    def call(self, inputs):
        return inputs * self.scale

    def get_config(self):
        config = super().get_config()
        config.update({"scale": self.scale})
        return config


class DDPGLearningAgent(QLearning):

    def __init__(
        self,
        env: Env,
        batch_size: int = 100,
        memory: int = 100000,
        actor_lr=0.001,
        critic_lr=0.002,
        discount_factor=0.99,
        tau=0.005,
        **kwargs,
    ):
        super().__init__(env=env, discount_factor=discount_factor, epsilon=0, **kwargs)
        self.actor_lr = actor_lr
        self.critic_lr = critic_lr
        self.tau = tau

        self.noise_std = 0.2
        self.noise_decay_rate = 0.995
        self.min_noise_std = 0.01

        self.memory: Memory = deque(maxlen=memory)
        self.actor: Model = None
        self.target_actor: Model = None
        self.critic: Model = None
        self.target_critic: Model = None

        self.batch_size = batch_size
        self.build_models()

    def build_models(self):
        # Build the actor and critic models
        self.actor = self.build_actor()
        self.target_actor = self.build_actor()
        self.critic = self.build_critic()
        self.target_critic = self.build_critic()

        self.actor.compile(optimizer=Adam(learning_rate=self.actor_lr))
        self.target_actor.compile(optimizer=Adam(learning_rate=self.actor_lr))
        self.critic.compile(optimizer=Adam(learning_rate=self.critic_lr))
        self.target_critic.compile(optimizer=Adam(learning_rate=self.critic_lr))

        self.update_target_weights(tau=1.0)
        self.noise = np.zeros(self.action_size)

    def build_actor(self):
        state_input = Input(shape=(self.state_size,))
        x = Dense(512, activation="relu")(state_input)
        x = Dense(256, activation="relu")(x)
        output = Dense(self.action_size, activation="tanh")(x)

        # Scale the output to the action space bounds if necessary
        if self.action_bound_low != -1 or self.action_bound_high != 1:
            output = ActionScalingLayer(self.action_bound_high)(output)
        return Model(inputs=state_input, outputs=output)

    def build_critic(self):
        state_input = Input(shape=(self.state_size,))
        action_input = Input(shape=(self.action_size,))
        x = Concatenate()([state_input, action_input])
        x = Dense(512, activation="relu")(x)
        x = Dense(256, activation="relu")(x)
        output = Dense(1)(x)
        return Model(inputs=[state_input, action_input], outputs=output)

    def update_target_weights(self, tau=None):
        if tau is None:
            tau = self.tau
        for target_param, param in zip(self.target_actor.weights, self.actor.weights):
            target_param.assign(tau * param + (1 - tau) * target_param)
        for target_param, param in zip(self.target_critic.weights, self.critic.weights):
            target_param.assign(tau * param + (1 - tau) * target_param)

    def remember(
        self,
        from_state: Any,
        to_state: Any,
        with_action: Any,
        reward: float,
        done: bool,
    ):
        self.memory.append((from_state, to_state, with_action, reward, done))

    def _ornstein_uhlenbeck_process(self, x, theta=THETA, mu=0, dt=DT, std=0.2):
        return (
            x
            + theta * (mu - x) * dt
            + std * np.sqrt(dt) * np.random.normal(size=self.action_size)
        )

    def do_get_state_action(self, state: Any) -> Any:
        state = tf.convert_to_tensor([state], dtype=tf.float32)
        actions = self.actor(state, training=False)[0].numpy()
        if self.learning:
            self.noise = self._ornstein_uhlenbeck_process(self.noise)
            actions += self.noise
        actions = tf.clip_by_value(
            actions, self.action_bound_low, self.action_bound_high
        )
        return actions

    def apply_decay(self):
        super().apply_decay()
        if self.noise_std > self.min_noise_std:
            self.noise_std *= self.noise_decay_rate
        else:
            self.noise_std = self.min_noise_std

    def end_step(self, batch_size: Optional[int] = None):
        if batch_size is None:
            batch_size = self.batch_size
        if len(self.memory) < batch_size:
            return

        # Takes a random minibatch from the memory
        minibatch = random.sample(self.memory, batch_size)

        # Extract states and next_states from the minibatch
        states, next_states, actions, rewards, dones = map(np.array, zip(*minibatch))

        states = tf.convert_to_tensor(states, dtype=tf.float32)
        new_states = tf.convert_to_tensor(next_states, dtype=tf.float32)
        rewards = tf.convert_to_tensor(rewards, dtype=tf.float32)
        actions = tf.convert_to_tensor(actions, dtype=tf.float32)

        with tf.GradientTape() as tape:
            target_actions = self.target_actor(new_states)
            target_critic_values = tf.squeeze(
                self.target_critic([new_states, target_actions]), 1
            )
            critic_value = tf.squeeze(self.critic([states, actions]), 1)
            target = rewards + self.discount_factor * target_critic_values * (1 - dones)
            critic_loss = tf.keras.losses.MSE(target, critic_value)
        critic_gradient = tape.gradient(critic_loss, self.critic.trainable_variables)
        self.critic.optimizer.apply_gradients(
            zip(critic_gradient, self.critic.trainable_variables)
        )
        with tf.GradientTape() as tape:
            policy_actions = self.actor(states)
            actor_loss = -self.critic([states, policy_actions])
            actor_loss = tf.math.reduce_mean(actor_loss)
        actor_gradient = tape.gradient(actor_loss, self.actor.trainable_variables)
        self.actor.optimizer.apply_gradients(
            zip(actor_gradient, self.actor.trainable_variables)
        )
        self.update_target_weights(self.tau)

    def get_default_file_extension(self) -> Tuple[str, str]:
        return None

    def save_to_file(self, directory: str):
        """Save actor and critic networks (including targets) to a directory."""
        os.makedirs(directory, exist_ok=True)

        self.actor.save(os.path.join(directory, "actor.keras"))
        self.critic.save(os.path.join(directory, "critic.keras"))

    def load_from_file(self, directory: str):
        """Load actor and critic networks (including targets) from a directory."""

        self.actor = load_model(
            os.path.join(directory, "actor.keras"),
            custom_objects={"mse": MeanSquaredError()},
            compile=False,
        )
        self.target_actor = load_model(
            os.path.join(directory, "actor.keras"),
            custom_objects={"mse": MeanSquaredError()},
            compile=False,
        )
        self.critic = load_model(
            os.path.join(directory, "critic.keras"),
            custom_objects={"mse": MeanSquaredError()},
            compile=False,
        )
        self.target_critic = load_model(
            os.path.join(directory, "critic.keras"),
            custom_objects={"mse": MeanSquaredError()},
            compile=False,
        )

        # Recompile models with their optimizers
        self.actor.compile(optimizer=Adam(learning_rate=self.actor_lr))
        self.target_actor.compile(optimizer=Adam(learning_rate=self.actor_lr))
        self.critic.compile(optimizer=Adam(learning_rate=self.critic_lr))
        self.target_critic.compile(optimizer=Adam(learning_rate=self.critic_lr))
        self.update_target_weights(tau=1.0)

        self.memory.clear()
