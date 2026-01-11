"""
Chemical reaction kinetics and equilibrium simulator.
Simulates concentration changes over time and finds optimal conditions.
"""

import numpy as np
from scipy.integrate import odeint
from scipy.optimize import minimize
import matplotlib.pyplot as plt
from typing import Callable, List, Tuple, Dict, Optional


class ReactionSystem:
    """
    Simulates a chemical reaction system.
    Supports various reaction orders and mechanisms.
    """

    def __init__(self, name: str = "Reaction"):
        self.name = name
        self.species = []
        self.initial_concentrations = {}
        self.rate_constants = {}
        self.temperature = 298.15  # Kelvin
        self.volume = 1.0  # Liters

    def add_species(self, name: str, initial_concentration: float):
        """Add a chemical species."""
        if name not in self.species:
            self.species.append(name)
        self.initial_concentrations[name] = initial_concentration

    def set_rate_constant(self, reaction_name: str, k: float, Ea: float = 0, A: float = None):
        """
        Set rate constant for a reaction.

        Args:
            reaction_name: Name of the reaction
            k: Rate constant at current temperature
            Ea: Activation energy (kJ/mol)
            A: Pre-exponential factor
        """
        self.rate_constants[reaction_name] = {
            'k': k,
            'Ea': Ea,
            'A': A if A is not None else k
        }

    def arrhenius_k(self, reaction_name: str, temperature: float) -> float:
        """
        Calculate rate constant at given temperature using Arrhenius equation.

        Args:
            reaction_name: Name of reaction
            temperature: Temperature in Kelvin

        Returns:
            Rate constant at temperature
        """
        if reaction_name not in self.rate_constants:
            raise ValueError(f"Reaction {reaction_name} not defined")

        params = self.rate_constants[reaction_name]
        A = params['A']
        Ea = params['Ea']

        if Ea == 0:
            return params['k']

        R = 8.314  # J/(mol·K)
        Ea_J = Ea * 1000  # Convert kJ to J

        return A * np.exp(-Ea_J / (R * temperature))


class FirstOrderReaction(ReactionSystem):
    """
    Simple first-order reaction: A -> B
    Rate = k[A]
    """

    def __init__(self, k: float = 0.1, A_init: float = 1.0, B_init: float = 0.0):
        super().__init__("First Order: A -> B")
        self.add_species('A', A_init)
        self.add_species('B', B_init)
        self.set_rate_constant('forward', k, Ea=50, A=1e10)

    def rate_equations(self, concentrations: np.ndarray, t: float, temperature: float) -> np.ndarray:
        """Define differential equations for the system."""
        A, B = concentrations
        k = self.arrhenius_k('forward', temperature)

        dA_dt = -k * A
        dB_dt = k * A

        return np.array([dA_dt, dB_dt])

    def simulate(self, time_points: np.ndarray, temperature: float = None) -> np.ndarray:
        """
        Simulate the reaction over time.

        Args:
            time_points: Array of time points
            temperature: Temperature in Kelvin

        Returns:
            Concentration profiles [time, species]
        """
        if temperature is None:
            temperature = self.temperature

        initial = np.array([
            self.initial_concentrations['A'],
            self.initial_concentrations['B']
        ])

        solution = odeint(self.rate_equations, initial, time_points, args=(temperature,))
        return solution


class ReversibleReaction(ReactionSystem):
    """
    Reversible reaction: A + B <-> C + D
    Forward rate = kf[A][B]
    Reverse rate = kr[C][D]
    """

    def __init__(self, kf: float = 0.1, kr: float = 0.01,
                 A_init: float = 1.0, B_init: float = 1.0,
                 C_init: float = 0.0, D_init: float = 0.0):
        super().__init__("Reversible: A + B <-> C + D")
        self.add_species('A', A_init)
        self.add_species('B', B_init)
        self.add_species('C', C_init)
        self.add_species('D', D_init)
        self.set_rate_constant('forward', kf, Ea=60, A=1e11)
        self.set_rate_constant('reverse', kr, Ea=80, A=1e10)

    def rate_equations(self, concentrations: np.ndarray, t: float, temperature: float) -> np.ndarray:
        """Define rate equations."""
        A, B, C, D = concentrations
        kf = self.arrhenius_k('forward', temperature)
        kr = self.arrhenius_k('reverse', temperature)

        forward_rate = kf * A * B
        reverse_rate = kr * C * D

        dA_dt = -forward_rate + reverse_rate
        dB_dt = -forward_rate + reverse_rate
        dC_dt = forward_rate - reverse_rate
        dD_dt = forward_rate - reverse_rate

        return np.array([dA_dt, dB_dt, dC_dt, dD_dt])

    def simulate(self, time_points: np.ndarray, temperature: float = None) -> np.ndarray:
        """Simulate the reaction."""
        if temperature is None:
            temperature = self.temperature

        initial = np.array([
            self.initial_concentrations['A'],
            self.initial_concentrations['B'],
            self.initial_concentrations['C'],
            self.initial_concentrations['D']
        ])

        solution = odeint(self.rate_equations, initial, time_points, args=(temperature,))
        return solution

    def equilibrium_constant(self, temperature: float) -> float:
        """Calculate equilibrium constant at temperature."""
        kf = self.arrhenius_k('forward', temperature)
        kr = self.arrhenius_k('reverse', temperature)
        return kf / kr


class CatalyzedReaction(ReactionSystem):
    """
    Enzyme-catalyzed reaction following Michaelis-Menten kinetics.
    E + S <-> ES -> E + P
    """

    def __init__(self, Vmax: float = 1.0, Km: float = 0.1,
                 S_init: float = 1.0, P_init: float = 0.0, E_total: float = 0.1):
        super().__init__("Catalyzed: E + S -> E + P")
        self.add_species('S', S_init)
        self.add_species('P', P_init)
        self.Vmax = Vmax
        self.Km = Km
        self.E_total = E_total

    def rate_equations(self, concentrations: np.ndarray, t: float) -> np.ndarray:
        """Michaelis-Menten kinetics."""
        S, P = concentrations

        rate = self.Vmax * S / (self.Km + S)

        dS_dt = -rate
        dP_dt = rate

        return np.array([dS_dt, dP_dt])

    def simulate(self, time_points: np.ndarray) -> np.ndarray:
        """Simulate the catalyzed reaction."""
        initial = np.array([
            self.initial_concentrations['S'],
            self.initial_concentrations['P']
        ])

        solution = odeint(self.rate_equations, initial, time_points)
        return solution


class ReactionOptimizer:
    """
    Optimize reaction conditions using numerical optimization.
    """

    def __init__(self, reaction_system: ReactionSystem):
        self.reaction_system = reaction_system

    def objective_yield(self, params: np.ndarray, target_time: float,
                       product_index: int) -> float:
        """
        Objective function: maximize product yield.

        Args:
            params: [temperature, concentrations...]
            target_time: Time to evaluate yield
            product_index: Index of product species

        Returns:
            Negative yield (for minimization)
        """
        temperature = params[0]

        # Update initial concentrations
        for i, species in enumerate(self.reaction_system.species):
            if i + 1 < len(params):
                self.reaction_system.initial_concentrations[species] = params[i + 1]

        # Simulate
        time_points = np.linspace(0, target_time, 100)
        try:
            result = self.reaction_system.simulate(time_points, temperature)
            product_yield = result[-1, product_index]
            return -product_yield  # Negative for minimization
        except:
            return 1e6  # Penalty for failed simulation

    def optimize_conditions(self, target_time: float = 10.0,
                          product_index: int = 1,
                          temp_bounds: Tuple[float, float] = (273, 373)) -> Dict:
        """
        Find optimal reaction conditions.

        Args:
            target_time: Time to evaluate
            product_index: Index of product to maximize
            temp_bounds: Temperature bounds (K)

        Returns:
            Dictionary with optimal conditions
        """
        # Initial guess
        x0 = [298.15]  # Temperature
        bounds = [temp_bounds]

        # Add concentration bounds
        for species in self.reaction_system.species:
            x0.append(self.reaction_system.initial_concentrations[species])
            bounds.append((0.001, 10.0))

        # Optimize
        result = minimize(
            lambda x: self.objective_yield(x, target_time, product_index),
            x0,
            method='L-BFGS-B',
            bounds=bounds
        )

        optimal = {
            'temperature': result.x[0],
            'concentrations': {},
            'yield': -result.fun,
            'success': result.success
        }

        for i, species in enumerate(self.reaction_system.species):
            optimal['concentrations'][species] = result.x[i + 1]

        return optimal


def plot_reaction(time_points: np.ndarray, concentrations: np.ndarray,
                 species_names: List[str], title: str = "Reaction Profile"):
    """
    Plot concentration vs time.

    Args:
        time_points: Time array
        concentrations: Concentration array [time, species]
        species_names: Names of species
        title: Plot title
    """
    plt.figure(figsize=(10, 6))

    for i, name in enumerate(species_names):
        plt.plot(time_points, concentrations[:, i], label=name, linewidth=2)

    plt.xlabel('Time', fontsize=12)
    plt.ylabel('Concentration (M)', fontsize=12)
    plt.title(title, fontsize=14)
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(f'{title.replace(" ", "_")}.png', dpi=150)
    plt.close()
    print(f"Plot saved: {title.replace(' ', '_')}.png")


def demo_simulations():
    """Demonstrate reaction simulations."""
    print("Virtual Chemical Lab - Reaction Simulations")
    print("="*60)

    # First-order reaction
    print("\n1. First-Order Reaction: A -> B")
    reaction1 = FirstOrderReaction(k=0.5, A_init=1.0)
    time = np.linspace(0, 10, 100)
    result1 = reaction1.simulate(time, temperature=298)

    print(f"Initial [A]: {result1[0, 0]:.3f} M")
    print(f"Final [A]: {result1[-1, 0]:.3f} M")
    print(f"Final [B]: {result1[-1, 1]:.3f} M")

    plot_reaction(time, result1, ['A', 'B'], "First_Order_Reaction")

    # Reversible reaction
    print("\n2. Reversible Reaction: A + B <-> C + D")
    reaction2 = ReversibleReaction(kf=0.5, kr=0.1, A_init=1.0, B_init=1.0)
    result2 = reaction2.simulate(time, temperature=298)

    K_eq = reaction2.equilibrium_constant(298)
    print(f"Equilibrium constant at 298K: {K_eq:.3f}")
    print(f"Final concentrations:")
    print(f"  [A]: {result2[-1, 0]:.3f} M")
    print(f"  [B]: {result2[-1, 1]:.3f} M")
    print(f"  [C]: {result2[-1, 2]:.3f} M")
    print(f"  [D]: {result2[-1, 3]:.3f} M")

    plot_reaction(time, result2, ['A', 'B', 'C', 'D'], "Reversible_Reaction")

    # Optimization
    print("\n3. Reaction Optimization")
    optimizer = ReactionOptimizer(reaction2)
    optimal = optimizer.optimize_conditions(target_time=10.0, product_index=2)

    if optimal['success']:
        print("Optimal conditions found:")
        print(f"  Temperature: {optimal['temperature']:.1f} K ({optimal['temperature']-273.15:.1f}°C)")
        print(f"  Optimal yield: {optimal['yield']:.3f} M")
        print("  Optimal concentrations:")
        for species, conc in optimal['concentrations'].items():
            print(f"    [{species}]: {conc:.3f} M")


if __name__ == "__main__":
    demo_simulations()
