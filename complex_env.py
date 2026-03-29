import gymnasium as gym
from gymnasium import spaces
import numpy as np
import math
from typing import Optional

class RealisticDemandPricingEnv(gym.Env):
    """
    Dynamic Pricing Environment with advanced demand models:
    - Linear (original)
    - Logit (S‑shaped, saturating)
    - Exponential (constant elasticity)

    All models can optionally include a reference price effect (customers compare
    the current price to a memory of past prices) and a multiplicative competitor
    influence.
    """
    metadata = {'render_modes': ['human']}

    def __init__(self,
                 initial_inventory: int = 200,
                 max_steps: int = 2000,
                 min_price: float = 1.0,
                 max_price: float = 50.0,
                 base_demand: float = 100.0,          # base level / scaling factor
                 price_sensitivity: float = 3.0,       # slope / sensitivity parameter
                 competitor_sensitivity: float = 2.5,   # strength of competitor influence
                 demand_model: str = 'linear',          # 'linear', 'logit', 'exponential'
                 max_demand: Optional[float] = None,    # saturation level (for logit/exp)
                 use_reference_price: bool = False,     # enable reference price dynamics
                 reference_price_alpha: float = 0.3,    # smoothing factor for reference
                 noise_model: str = 'poisson'):         # 'poisson' or 'normal'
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
        self.reference_price = (min_price + max_price) / 2.0   # initial reference

        # Action space: continuous price
        self.action_space = spaces.Box(
            low=np.array([min_price]),
            high=np.array([max_price]),
            dtype=np.float32
        )

        # Observation space: [inventory (norm), time_left (norm), competitor_price (norm)]
        # Reference price is *not* observed – it is a hidden state, adding realism.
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

    def _compute_expected_demand(self, price: float) -> float:
        """Calculate expected demand before noise, based on the selected model."""
        # 1. Seasonality factor (same as before)
        time_factor = math.sin((self.current_step / self.max_steps) * math.pi)
        seasonality = 1.0 + 0.5 * time_factor

        # 2. Competitor influence (multiplicative, always positive)
        #    Use exp() to ensure positivity and symmetry around zero difference.
        comp_effect = np.exp(self.competitor_sensitivity * (self.competitor_price - price))

        # 3. Price effect according to chosen model
        if self.demand_model == 'linear':
            # Linear model (original, but we keep it for comparison)
            raw_demand = self.base_demand - self.price_sensitivity * price
            # Competitor effect is additive in original, but we now make it multiplicative
            # to keep it consistent across models. You can switch back to additive if desired.
            raw_demand += self.competitor_sensitivity * (self.competitor_price - price)
            expected = max(0.0, raw_demand) * seasonality

        elif self.demand_model == 'logit':
            # S‑shaped demand: saturates at max_demand, inflection at reference_price
            # price_sensitivity controls the steepness (positive = demand decreases with price)
            if self.use_reference_price:
                ref = self.reference_price
            else:
                ref = (self.min_price + self.max_price) / 2.0   # fixed reference
            logit = 1.0 / (1.0 + np.exp(self.price_sensitivity * (price - ref)))
            expected = self.max_demand * logit * comp_effect * seasonality

        elif self.demand_model == 'exponential':
            # Constant elasticity: demand = max_demand * exp(-alpha * price)
            exp_factor = np.exp(-self.price_sensitivity * price)
            expected = self.max_demand * exp_factor * comp_effect * seasonality

        else:
            raise ValueError(f"Unknown demand_model: {self.demand_model}")

        return max(0.0, expected)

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
        self.competitor_price = np.clip(self.competitor_price + comp_shift, self.min_price, self.max_price)

        # 2. Update reference price (if enabled)
        if self.use_reference_price:
            self.reference_price = (self.reference_price_alpha * price +
                                    (1 - self.reference_price_alpha) * self.reference_price)

        # 3. Compute expected demand
        expected_demand = self._compute_expected_demand(price)

        # 4. Add stochasticity (Poisson or Normal)
        if self.noise_model == 'poisson':
            actual_demand = self.np_random.poisson(expected_demand)
        else:  # normal (with clipping to avoid negative)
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
