# Virtual Chemical Lab Simulator

Simulates chemical reaction kinetics, equilibrium, and uses reinforcement learning to discover optimal reaction conditions.

## Features

- **Reaction Kinetics**: ODE-based simulation of concentration changes
- **Arrhenius Equation**: Temperature-dependent rate constants
- **Equilibrium Calculations**: Reversible reactions and equilibrium constants
- **Numerical Optimization**: Find optimal conditions using scipy
- **Reinforcement Learning**: AI agent learns optimal control policies
- **Visualization**: Plot concentration profiles and optimization results

## Installation

```bash
pip install numpy scipy matplotlib gymnasium stable-baselines3
```

## Usage

### 1. Basic Reaction Simulation

```python
from simulator import FirstOrderReaction, ReversibleReaction
import numpy as np

# First-order reaction: A -> B
reaction = FirstOrderReaction(k=0.5, A_init=1.0)
time = np.linspace(0, 10, 100)
result = reaction.simulate(time, temperature=298)

print(f"Initial [A]: {result[0, 0]:.3f} M")
print(f"Final [B]: {result[-1, 1]:.3f} M")
```

### 2. Reversible Reactions

```python
# A + B <-> C + D
reaction = ReversibleReaction(
    kf=0.5, kr=0.1,
    A_init=1.0, B_init=1.0
)

result = reaction.simulate(time, temperature=298)

# Calculate equilibrium constant
K_eq = reaction.equilibrium_constant(298)
print(f"K_eq at 298K: {K_eq:.3f}")
```

### 3. Numerical Optimization

```python
from simulator import ReactionOptimizer

# Optimize conditions for maximum yield
optimizer = ReactionOptimizer(reaction)
optimal = optimizer.optimize_conditions(
    target_time=10.0,
    product_index=2,  # Optimize for species C
    temp_bounds=(273, 373)
)

print(f"Optimal temperature: {optimal['temperature']:.1f} K")
print(f"Optimal yield: {optimal['yield']:.3f} M")
```

### 4. Reinforcement Learning Optimization

```python
from rl_optimizer import train_rl_optimizer, evaluate_rl_optimizer

# Train RL agent
model, callback = train_rl_optimizer(
    total_timesteps=50000,
    algorithm='PPO'
)

# Evaluate trained agent
results = evaluate_rl_optimizer(model, n_episodes=10)
```

## Supported Reaction Types

### First-Order Reactions
```
A → B
Rate = k[A]
```

### Second-Order Reactions
```
A + B → C + D
Rate = k[A][B]
```

### Reversible Reactions
```
A + B ⇌ C + D
Forward rate = kf[A][B]
Reverse rate = kr[C][D]
```

### Enzyme-Catalyzed Reactions
```
E + S → E + P
Michaelis-Menten kinetics:
v = Vmax[S] / (Km + [S])
```

## Temperature Effects

All reactions use the Arrhenius equation:
```
k(T) = A × exp(-Ea / RT)
```

Where:
- `A`: Pre-exponential factor
- `Ea`: Activation energy (kJ/mol)
- `R`: Gas constant (8.314 J/(mol·K))
- `T`: Temperature (K)

## Optimization Methods

### Numerical Optimization (scipy)
- Uses L-BFGS-B algorithm
- Finds global optimum efficiently
- Fast for simple systems
- Requires differentiable objective

### Reinforcement Learning
- Model-free learning
- Handles complex constraints
- Discovers non-obvious strategies
- Learns from trial and error

## RL Environment

The RL agent controls:
- Temperature (273-400 K)
- Initial concentrations
- Reaction timing

Reward function considers:
- Product yield (maximize)
- Energy cost (minimize extreme temperatures)
- Material cost (minimize waste)
- Selectivity (favor desired product)

## Running Demos

```bash
# Basic simulations
python simulator.py

# RL optimization
python rl_optimizer.py
```

## Applications

- **Process Optimization**: Find best conditions for industrial reactions
- **Green Chemistry**: Minimize energy and material usage
- **Education**: Teach kinetics and equilibrium concepts
- **Research**: Explore reaction mechanisms
- **Drug Synthesis**: Optimize pharmaceutical production

## Advanced Usage

### Custom Reaction Systems

```python
from simulator import ReactionSystem
import numpy as np

class CustomReaction(ReactionSystem):
    def __init__(self):
        super().__init__("Custom Reaction")
        self.add_species('A', 1.0)
        self.add_species('B', 0.0)
        self.set_rate_constant('forward', 0.1)

    def rate_equations(self, concentrations, t, temperature):
        A, B = concentrations
        k = self.arrhenius_k('forward', temperature)

        dA_dt = -k * A**2  # Second-order in A
        dB_dt = k * A**2

        return np.array([dA_dt, dB_dt])
```

### Multi-Step Reactions

```python
# A → B → C
# Model as coupled ODEs with intermediate B
```

### Custom RL Rewards

```python
from rl_optimizer import ReactionOptimizationEnv

class CustomEnv(ReactionOptimizationEnv):
    def _calculate_reward(self):
        # Custom reward function
        product_yield = self.concentrations['C']
        purity = product_yield / sum(self.concentrations.values())
        energy_cost = abs(self.temperature - 298) / 100

        return product_yield * 10 + purity * 5 - energy_cost * 2
```

## Tips for Better Results

### Simulation
- Use appropriate time scales (seconds, minutes, hours)
- Check numerical stability with smaller time steps
- Validate against experimental data

### Optimization
- Provide reasonable bounds for variables
- Use multiple initial guesses to avoid local optima
- Consider constraints (safety, cost, equipment limits)

### RL Training
- Train for at least 50,000 timesteps
- Use PPO for stable training
- Tune reward function weights
- Evaluate on multiple episodes

## Performance

- **First-order reaction**: <0.1s for 100 time points
- **Reversible reaction**: <0.5s for 100 time points
- **Optimization**: 1-10s depending on complexity
- **RL training**: 5-30 minutes for 50k timesteps

## Validation

Compare simulations with:
- Analytical solutions (when available)
- Experimental kinetic data
- Literature values for rate constants
- Known equilibrium constants
