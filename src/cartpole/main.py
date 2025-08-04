import gymnasium as gym
from tqdm import tqdm

from common.DeepQLearning import DQLAgentDiscreteAction
from common import Trainer


class CartPoleTrainer(Trainer[DQLAgentDiscreteAction]):
    def __init__(self, dqlagent: DQLAgentDiscreteAction, render: bool = True):
        super().__init__(dqlagent, render=render)
        self.name = "Cart Pole DQL Agent"


def main():
    env = gym.make(
        "CartPole-v1",
        render_mode="human",
    )
    env.metadata["render_fps"] = 360

    agent = DQLAgentDiscreteAction(
        env,
        discount_factor=0.95,
        learning_rate=0.01,
        epsilon=1,
        epsilon_decay_rate=0.995,
        min_epsilon=0.01,
    )
    trainer = CartPoleTrainer(agent)
    trainer.train_interactive_gui(episodes=100)


if __name__ == "__main__":
    main()
