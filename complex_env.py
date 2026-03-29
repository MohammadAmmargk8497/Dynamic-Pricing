import gymnasium as gym
from gymnasium import spaces
import numpy as np
import math
from typing import Optional


class RealisticDemandPricingEnv(gym.Env):
    """
    Dynamic Pricing Environment with advanced demand models:
    - Linear (original)
    - Logit (S-shaped, saturating)
    - Exponential (constant elasticity)

    All models can optionally include a reference price effect and a
    multiplicative competitor influence.
    """
    metadata = {'render_modes': ['human']}

    # Hard ceiling so Poisson never receives an unreasonable lambda
    MAX_EXPECTED_DEMAND = 5000.0

    def __init__(self,
                 initial_inventory: int = 200,
                 max_steps: int = 2000,
                 min_price: float = 1.0,
                 max_price: float = 50.0,
                 base_demand: float = 100.0,
                 price_sensitivity: float = 3.0,
                 competitor_sensitivity: float = 2.5,
                 demand_model: str = 'linear',
                 max_demand: Optional[float] = None,
                 use_reference_price: bool = False,
                 reference_price_alpha: float = 0.3,
                 noise_model: str = 'poisson'):
        super().__init__()

        # Core parameters
        self.initial_inventory = initial_inventory
        self.max_steps = max_steps
        self.min_price = min_price
        self.max_price = max_price
        self.base_demand = base_demand
        self.price_sensitivity = price_sensitivity
        self.competitor_sensitivity = competitor_sensitivity

        # Demand model selection
        self.demand_model = demand_model
        self.max_demand = max_demand if max_demand is not None else 2.5 * base_demand
        self.use_reference_price = use_reference_price
        self.reference_price_alpha = reference_price_alpha
        self.noise_model = noise_model

        # State variables
        self.current_inventory = initial_inventory
        self.current_step = 0
        self.competitor_price = np.random.uniform(min_price, max_price)
        self.reference_price = (min_price + max_price) / 2.0

        # Action space: continuous price
        self.action_space = spaces.Box(
            low=np.array([min_price]),
            high=np.array([max_price]),
            dtype=np.float32
        )

        # Observation space: [inventory (norm), time_left (norm), competitor_price (norm)]
        self.observation_space = spaces.Box(
            low=np.array([0.0, 0.0, 0.0]),
            high=np.array([1.0, 1.0, 1.0]),
            dtype=np.float32
        )

    def _get_obs(self):
        inv_norm = self.current_inventory / self.initial_inventory
        time_norm = (self.max_steps - self.current_step) / self.max_steps
        comp_norm = (self.competitor_price - self.min_price) / (self.max_price - self.min_price + 1e-8)
        return np.array([inv_norm, time_norm, comp_norm], dtype=np.float32)

    def _get_info(self):
        return {
            "inventory": self.current_inventory,
            "step": self.current_step,
            "competitor_price": self.competitor_price,
            "reference_price": self.reference_price,
            "demand_model": self.demand_model
        }

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)

        self.current_inventory = self.initial_inventory
        self.current_step = 0
        self.competitor_price = self.np_random.uniform(self.min_price, self.max_price)
        self.reference_price = (self.min_price + self.max_price) / 2.0

        observation = self._get_obs()
        info = self._get_info()
        return observation, info

    def _competitor_effect(self, price: float) -> float:
        """Bounded competitor effect that cannot explode.

        Uses a clipped exponential so the multiplier stays in a
        reasonable range regardless of the price gap.
        """
        diff = self.competitor_sensitivity * (self.competitor_price - price)
        # Clamp the exponent to [-5, 5] → multiplier in [~0.007, ~148]
        diff_clamped = np.clip(diff, -5.0, 5.0)
        return np.exp(diff_clamped)

    def _compute_expected_demand(self, price: float) -> float:
        """Calculate expected demand before noise."""
        # 1. Seasonality
        time_factor = math.sin((self.current_step / self.max_steps) * math.pi)
        seasonality = 1.0 + 0.5 * time_factor

        # 2. Competitor influence (bounded)
        comp_effect = self._competitor_effect(price)

        # 3. Price effect according to chosen model
        if self.demand_model == 'linear':
            raw_demand = self.base_demand - self.price_sensitivity * price
            raw_demand += self.competitor_sensitivity * (self.competitor_price - price)
            expected = max(0.0, raw_demand) * seasonality

        elif self.demand_model == 'logit':
            ref = self.reference_price if self.use_reference_price else (self.min_price + self.max_price) / 2.0
            logit = 1.0 / (1.0 + np.exp(self.price_sensitivity * (price - ref)))
            expected = self.max_demand * logit * comp_effect * seasonality

        elif self.demand_model == 'exponential':
            exp_factor = np.exp(-self.price_sensitivity * price)
            expected = self.max_demand * exp_factor * comp_effect * seasonality

        else:
            raise ValueError(f"Unknown demand_model: {self.demand_model}")

        # Hard cap to keep Poisson stable
        return min(max(0.0, expected), self.MAX_EXPECTED_DEMAND)

    def compute_oracle_revenue(self, price_arms):
        best = 0
        for p in price_arms:
            demand = self._compute_expected_demand(p)
            revenue = p * demand
            best = max(best, revenue)
        return best

    def step(self, action):
        price = np.clip(action[0], self.min_price, self.max_price)

        # 1. Update competitor price (random walk)
        comp_shift = self.np_random.normal(0, 2.0)
        self.competitor_price = np.clip(
            self.competitor_price + comp_shift, self.min_price, self.max_price
        )

        # 2. Update reference price (if enabled)
        if self.use_reference_price:
            self.reference_price = (
                self.reference_price_alpha * price +
                (1 - self.reference_price_alpha) * self.reference_price
            )

        # 3. Compute expected demand (now safely capped)
        expected_demand = self._compute_expected_demand(price)

        # 4. Add stochasticity
        if self.noise_model == 'poisson':
            actual_demand = self.np_random.poisson(expected_demand)
        else:
            std = max(1.0, 0.1 * expected_demand)
            actual_demand = max(0, int(round(self.np_random.normal(expected_demand, std))))

        # 5. Sales limited by inventory
        sales = min(actual_demand, self.current_inventory)
        self.current_inventory -= sales
        self.current_step += 1

        # 6. Reward = revenue
        reward = sales * price

        # 7. Termination conditions
        terminated = self.current_inventory <= 0
        truncated = self.current_step >= self.max_steps

        observation = self._get_obs()
        info = self._get_info()
        info.update({
            "actual_demand": actual_demand,
            "sales": sales,
            "price": price,
            "revenue": reward,
            "expected_demand": expected_demand
        })

        return observation, reward, terminated, truncated, info

    def render(self):
        print(f"Step: {self.current_step}/{self.max_steps} | "
              f"Inv: {self.current_inventory}/{self.initial_inventory} | "
              f"Comp: ${self.competitor_price:.2f} | "
              f"Ref: ${self.reference_price:.2f}")