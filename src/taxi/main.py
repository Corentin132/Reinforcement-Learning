import gymnasium as gym
import platform

from common.QTable import QTableDiscrete
from common.Trainer import Trainer


class TaxiTrainer(Trainer[QTableDiscrete]):
    def __init__(self, qtable: QTableDiscrete, render: bool = True):
        super().__init__(qlearning=qtable, render=render)
        self.name = "Taxi Driver Q-Learning"

    def preprocess_env_step_result(self, step_output):
        new_state, reward, terminated, truncated, info = step_output
        
        # Penalize illegal moves more heavily to help the agent learn faster
        if reward == -10:  # Illegal pickup/drop-off
            reward = -20
        
        return new_state, reward, terminated, truncated, info


def main():
    MAX_EPISODES = 500
    
    # Detect macOS to avoid pygame threading issues
    render_mode = "human"
    if platform.system() == "Darwin":  # macOS
        render_mode = "ansi"  # Use text-based rendering on macOS
        print("macOS detected: Using text-based rendering to avoid threading issues")
    
    # Create the Taxi environment
    env = gym.make(
        "Taxi-v3",
        render_mode=render_mode,
    )
    
    if render_mode == "human":
        env.metadata["render_fps"] = 10  # Slower rendering for better visualization

    # Create Q-Table agent with appropriate hyperparameters for Taxi
    qtable = QTableDiscrete(
        env=env,
        epsilon=1.0,          # Start with full exploration
        epsilon_decay_rate=0.995,  # Gradual decay
        min_epsilon=0.01,     # Small minimum for some exploration
        learning_rate=0.7,    # Higher learning rate for faster convergence
        discount_factor=0.95  # High discount for long-term planning
    )
    
    # Create trainer and start interactive training
    trainer = TaxiTrainer(qtable)
    trainer.train_interactive_gui(episodes=MAX_EPISODES)


if __name__ == "__main__":
    main() 