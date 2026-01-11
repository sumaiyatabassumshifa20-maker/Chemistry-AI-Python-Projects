"""
Reinforcement learning for reaction condition optimization.
Uses RL to discover optimal temperature, concentration, and timing.
"""

import numpy as np
import gymnasium as gym
from gymnasium import spaces
from stable_baselines3 import PPO, A2C
from stable_baselines3.common.vec_env import DummyVecEnv
from stable_baselines3.common.callbacks import BaseCallback
import matplotlib.pyplot as plt
from typing import Tuple, Dict

from simulator import ReversibleReaction, FirstOrderReaction


class ReactionOptimizationEnv(gym.Env):
    """
    Gym environment for optimizing chemical reactions.
    Agent controls temperature and initial concentrations.
    """

    def __init__(self, reaction_type='reversible', max_steps=50):
        super(ReactionOptimizationEnv, self).__init__()

        self.reaction_type = reaction_type
        self.max_steps = max_steps
        self.current_step = 0

        # Action space: [temperature_change, concentration_A_change, concentration_B_change]
        # Values in [-1, 1], scaled to actual ranges
        self.action_space = spaces.Box(
            low=np.array([-1, -1, -1]),
            high=np.array([1, 1, 1]),
            dtype=np.float32
        )

        # Observation space: [temperature, [A], [B], [C], [D], time]
        self.observation_space = spaces.Box(
            low=np.array([273, 0, 0, 0, 0, 0]),
            high=np.array([400, 10, 10, 10, 10, 100]),
            dtype=np.float32
        )

        # Initialize state
        self.temperature = 298.15
        self.concentrations = {'A': 1.0, 'B': 1.0, 'C': 0.0, 'D': 0.0}
        self.time = 0

        # Target: maximize product C
        self.target_species = 'C'

    def reset(self, seed=None, options=None):
        """Reset environment."""
        super().reset(seed=seed)

        self.current_step = 0
        self.temperature = 298.15
        self.concentrations = {'A': 1.0, 'B': 1.0, 'C': 0.0, 'D': 0.0}
        self.time = 0

        obs = self._get_observation()
        return obs, {}

    def _get_observation(self) -> np.ndarray:
        """Get current observation."""
        return np.array([
            self.temperature,
            self.concentrations['A'],
            self.concentrations['B'],
            self.concentrations['C'],
            self.concentrations['D'],
            self.time
        ], dtype=np.float32)

    def step(self, action: np.ndarray) -> Tuple[np.ndarray, float, bool, bool, Dict]:
        """Take a step in the environment."""
        self.current_step += 1

        # Scale actions to appropriate ranges
        temp_change = action[0] * 10  # ±10 K
        conc_A_change = action[1] * 0.2  # ±0.2 M
        conc_B_change = action[2] * 0.2  # ±0.2 M

        # Apply actions with constraints
        self.temperature = np.clip(self.temperature + temp_change, 273, 400)
        self.concentrations['A'] = np.clip(self.concentrations['A'] + conc_A_change, 0.01, 5.0)
        self.concentrations['B'] = np.clip(self.concentrations['B'] + conc_B_change, 0.01, 5.0)

        # Simulate reaction for small time step
        dt = 0.5
        self.time += dt

        # Create reaction system with current conditions
        reaction = ReversibleReaction(
            kf=0.5, kr=0.1,
            A_init=self.concentrations['A'],
            B_init=self.concentrations['B'],
            C_init=self.concentrations['C'],
            D_init=self.concentrations['D']
        )

        # Simulate
        time_points = np.array([0, dt])
        result = reaction.simulate(time_points, temperature=self.temperature)

        # Update concentrations
        self.concentrations['A'] = max(result[-1, 0], 0)
        self.concentrations['B'] = max(result[-1, 1], 0)
        self.concentrations['C'] = max(result[-1, 2], 0)
        self.concentrations['D'] = max(result[-1, 3], 0)

        # Calculate reward
        reward = self._calculate_reward()

        # Check if done
        terminated = self.current_step >= self.max_steps
        truncated = False

        obs = self._get_observation()
        info = {
            'product_concentration': self.concentrations[self.target_species],
            'temperature': self.temperature
        }

        return obs, reward, terminated, truncated, info

    def _calculate_reward(self) -> float:
        """Calculate reward based on product yield and efficiency."""
        # Reward for high product concentration
        product_reward = self.concentrations[self.target_species] * 10

        # Penalty for extreme temperatures (energy cost)
        temp_penalty = -0.01 * abs(self.temperature - 298) ** 2 / 100

        # Penalty for excess reactants (material cost)
        waste_penalty = -0.1 * (self.concentrations['A'] + self.concentrations['B'])

        # Bonus for selectivity
        if self.concentrations['C'] > 0:
            selectivity = self.concentrations['C'] / (self.concentrations['C'] + self.concentrations['D'] + 1e-6)
            selectivity_bonus = selectivity * 2
        else:
            selectivity_bonus = 0

        total_reward = product_reward + temp_penalty + waste_penalty + selectivity_bonus

        return total_reward


class TrainingCallback(BaseCallback):
    """Callback to monitor training progress."""

    def __init__(self, verbose=0):
        super(TrainingCallback, self).__init__(verbose)
        self.episode_rewards = []
        self.episode_lengths = []

    def _on_step(self) -> bool:
        if self.locals.get('dones')[0]:
            info = self.locals['infos'][0]
            if 'episode' in self.locals:
                self.episode_rewards.append(self.locals['episode']['r'])
                self.episode_lengths.append(self.locals['episode']['l'])
        return True


def train_rl_optimizer(total_timesteps=50000, algorithm='PPO'):
    """
    Train RL agent to optimize reaction conditions.

    Args:
        total_timesteps: Number of training timesteps
        algorithm: RL algorithm ('PPO' or 'A2C')

    Returns:
        Trained model
    """
    print(f"Training {algorithm} agent for reaction optimization...")
    print("="*60)

    # Create environment
    env = DummyVecEnv([lambda: ReactionOptimizationEnv()])

    # Create model
    if algorithm == 'PPO':
        model = PPO('MlpPolicy', env, verbose=1,
                   learning_rate=3e-4,
                   n_steps=2048,
                   batch_size=64,
                   n_epochs=10)
    elif algorithm == 'A2C':
        model = A2C('MlpPolicy', env, verbose=1,
                   learning_rate=7e-4,
                   n_steps=5)
    else:
        raise ValueError(f"Unknown algorithm: {algorithm}")

    # Train
    callback = TrainingCallback()
    model.learn(total_timesteps=total_timesteps, callback=callback)

    print("\nTraining complete!")

    return model, callback


def evaluate_rl_optimizer(model, n_episodes=10):
    """
    Evaluate trained RL agent.

    Args:
        model: Trained model
        n_episodes: Number of evaluation episodes

    Returns:
        Evaluation results
    """
    print("\nEvaluating trained agent...")
    print("="*60)

    env = ReactionOptimizationEnv()

    results = {
        'rewards': [],
        'final_products': [],
        'temperatures': [],
        'trajectories': []
    }

    for episode in range(n_episodes):
        obs, _ = env.reset()
        done = False
        episode_reward = 0
        trajectory = []

        while not done:
            action, _ = model.predict(obs, deterministic=True)
            obs, reward, terminated, truncated, info = env.step(action)
            done = terminated or truncated
            episode_reward += reward

            trajectory.append({
                'time': env.time,
                'temperature': info['temperature'],
                'product': info['product_concentration']
            })

        results['rewards'].append(episode_reward)
        results['final_products'].append(env.concentrations['C'])
        results['temperatures'].append(env.temperature)
        results['trajectories'].append(trajectory)

        print(f"Episode {episode+1}: Reward={episode_reward:.2f}, "
              f"Final [C]={env.concentrations['C']:.3f} M, "
              f"Temp={env.temperature:.1f} K")

    # Statistics
    print("\n" + "="*60)
    print("Evaluation Statistics:")
    print(f"Average reward: {np.mean(results['rewards']):.2f} ± {np.std(results['rewards']):.2f}")
    print(f"Average final product: {np.mean(results['final_products']):.3f} ± {np.std(results['final_products']):.3f} M")
    print(f"Average temperature: {np.mean(results['temperatures']):.1f} ± {np.std(results['temperatures']):.1f} K")

    return results


def plot_rl_results(results):
    """Plot RL optimization results."""
    fig, axes = plt.subplots(2, 2, figsize=(12, 10))

    # Plot 1: Rewards distribution
    axes[0, 0].hist(results['rewards'], bins=20, alpha=0.7, color='blue')
    axes[0, 0].set_xlabel('Episode Reward')
    axes[0, 0].set_ylabel('Frequency')
    axes[0, 0].set_title('Distribution of Episode Rewards')
    axes[0, 0].grid(True, alpha=0.3)

    # Plot 2: Final product concentrations
    axes[0, 1].hist(results['final_products'], bins=20, alpha=0.7, color='green')
    axes[0, 1].set_xlabel('Final Product Concentration (M)')
    axes[0, 1].set_ylabel('Frequency')
    axes[0, 1].set_title('Distribution of Final Product Yields')
    axes[0, 1].grid(True, alpha=0.3)

    # Plot 3: Temperature trajectory (first episode)
    trajectory = results['trajectories'][0]
    times = [t['time'] for t in trajectory]
    temps = [t['temperature'] for t in trajectory]
    axes[1, 0].plot(times, temps, linewidth=2, color='red')
    axes[1, 0].set_xlabel('Time')
    axes[1, 0].set_ylabel('Temperature (K)')
    axes[1, 0].set_title('Temperature Profile (Sample Episode)')
    axes[1, 0].grid(True, alpha=0.3)

    # Plot 4: Product formation trajectory
    products = [t['product'] for t in trajectory]
    axes[1, 1].plot(times, products, linewidth=2, color='purple')
    axes[1, 1].set_xlabel('Time')
    axes[1, 1].set_ylabel('Product Concentration (M)')
    axes[1, 1].set_title('Product Formation (Sample Episode)')
    axes[1, 1].grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig('rl_optimization_results.png', dpi=150)
    plt.close()
    print("\nPlot saved: rl_optimization_results.png")


def demo_rl_optimization():
    """Demonstrate RL-based reaction optimization."""
    print("Reinforcement Learning for Reaction Optimization")
    print("="*60)

    # Train agent
    model, callback = train_rl_optimizer(total_timesteps=20000, algorithm='PPO')

    # Save model
    model.save("reaction_optimizer_ppo")
    print("\nModel saved: reaction_optimizer_ppo.zip")

    # Evaluate
    results = evaluate_rl_optimizer(model, n_episodes=10)

    # Plot results
    plot_rl_results(results)

    print("\n" + "="*60)
    print("RL Optimization Complete!")
    print("="*60)


if __name__ == "__main__":
    demo_rl_optimization()
