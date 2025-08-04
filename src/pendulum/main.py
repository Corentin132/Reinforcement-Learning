import gymnasium as gym
from tqdm import tqdm

from common.DDPGLearning import DDPGLearningAgent

from common import Trainer


class PendulumTrainer(Trainer[DDPGLearningAgent]):
    def __init__(self, dqlagent: DDPGLearningAgent, render: bool = True):
        super().__init__(dqlagent, render=render)
        self.name = "Pendulum DDPG Agent"


def main():
    env = gym.make(
        "Pendulum-v1",
        render_mode="human",
    )
    env.metadata["render_fps"] = 30

    agent = DDPGLearningAgent(
        env,
        batch_size=64,
        discount_factor=0.99,
        learning_rate=0.01,
        min_epsilon=0.01,
        memory=1000000,
    )
    trainer = PendulumTrainer(agent)
    trainer.train_interactive_gui(episodes=1000)


if __name__ == "__main__":
    main()
