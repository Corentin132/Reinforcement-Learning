import gymnasium as gym
from gymnasium.envs.toy_text.frozen_lake import generate_random_map

from common.QTable import QTableDiscrete
from common.Trainer import Trainer


class FrozenLakeTrainer(Trainer[QTableDiscrete]):
    def __init__(self, qtable: QTableDiscrete, render: bool = True):
        super().__init__(qlearning=qtable, render=render)
        self.name = "Frozen Lake Q-Learning"

    def preprocess_env_step_result(self, step_output):
        new_state, reward, terminated, _truncated, _info = step_output
        # We run into a hole
        if reward == 0 and terminated:
            reward = -1
        # We run into a wall
        if new_state == self.current_state:
            self.qlearning.set_action_qvalue(self.current_state, self.last_action, -1)
        return new_state, reward, terminated, _truncated, _info


def main():
    MAX_EPISODES = 150
    env = gym.make(
        "FrozenLake-v1",
        desc=generate_random_map(size=6),
        map_name="4x4",
        is_slippery=False,
        render_mode="human",
    )
    env.metadata["render_fps"] = 360

    qtable = QTableDiscrete(
        env=env, epsilon=1, epsilon_decay_rate=0.99, min_epsilon=0.02
    )
    trainer = FrozenLakeTrainer(qtable)
    trainer.train_interactive_gui(episodes=MAX_EPISODES)


if __name__ == "__main__":
    main()
