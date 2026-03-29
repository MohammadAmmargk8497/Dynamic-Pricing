import numpy as np
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression
import gymnasium as gym
from complex_env import RealisticDemandPricingEnv

# Register the environment if not already registered
try:
    gym.envs.registration.register(
        id='RealisticDemandPricingEnv-v0',
        entry_point='complex_env:RealisticDemandPricingEnv',
    )
except gym.error.Error:
    pass  # Already registered

# ==========================================
# 1. Strategies
# ==========================================

class StaticPricingAgent:
    """Strategy 1: Static Pricing — always picks the middle arm."""
    def __init__(self, price_arms):
        self.price_arms = price_arms
        self.best_arm_idx = len(price_arms) // 2

    def get_action(self, step):
        return self.best_arm_idx

    def update(self, action, reward):
        pass

    def reset(self):
        pass


class RegressionPricingAgent:
    """Strategy 2: Regression-Based Pricing
    
    Fixes:
    - Increased exploration phase (now a parameter, default 200)
    - Re-fits periodically instead of once, so it can adapt to
      non-stationarity (competitor drift, seasonality, reference price)
    - Still uses linear regression (intentionally — it's meant to be
      a 'traditional ML' baseline that assumes linearity)
    """
    def __init__(self, price_arms, exploration_steps=200, refit_interval=100):
        self.price_arms = price_arms
        self.num_arms = len(price_arms)
        self.exploration_steps = exploration_steps
        self.refit_interval = refit_interval
        self.history_prices = []
        self.history_demands = []
        self.best_arm_idx = self.num_arms // 2  # safer default than 0
        self.model_fitted = False
        self.steps_since_fit = 0

    def get_action(self, step):
        if step < self.exploration_steps:
            return np.random.randint(self.num_arms)
        else:
            # Refit periodically to adapt to drift
            if not self.model_fitted or self.steps_since_fit >= self.refit_interval:
                self.fit_model()
                self.steps_since_fit = 0
            return self.best_arm_idx

    def update(self, action, reward, demand):
        self.history_prices.append(self.price_arms[action])
        self.history_demands.append(demand)
        self.steps_since_fit += 1

    def fit_model(self):
        # Use a recent window so the model tracks non-stationarity
        window = 300
        prices = np.array(self.history_prices[-window:])
        demands = np.array(self.history_demands[-window:])

        if len(set(prices)) > 1:
            X = prices.reshape(-1, 1)
            y = demands
            model = LinearRegression()
            model.fit(X, y)

            expected_revenues = []
            for p in self.price_arms:
                pred_demand = max(0, model.predict([[p]])[0])
                expected_revenues.append(p * pred_demand)

            self.best_arm_idx = np.argmax(expected_revenues)
        else:
            self.best_arm_idx = self.num_arms // 2
        self.model_fitted = True

    def reset(self):
        self.history_prices = []
        self.history_demands = []
        self.best_arm_idx = self.num_arms // 2
        self.model_fitted = False
        self.steps_since_fit = 0


class EpsilonGreedyAgent:
    """Strategy 3A: Epsilon-Greedy
    
    Fixes:
    - Uses decaying epsilon so it explores aggressively early
      then exploits more over time
    - Initialises Q-values optimistically (high) to encourage
      early exploration of all arms
    """
    def __init__(self, price_arms, epsilon_start=0.3, epsilon_end=0.05, decay_steps=500):
        self.price_arms = price_arms
        self.num_arms = len(price_arms)
        self.epsilon_start = epsilon_start
        self.epsilon_end = epsilon_end
        self.decay_steps = decay_steps
        # Optimistic initialisation: start Q-values high so every arm
        # looks attractive until actually tried
        self.q_values = np.full(self.num_arms, 5000.0)
        self.arm_counts = np.zeros(self.num_arms)

    def _current_epsilon(self, step):
        progress = min(1.0, step / self.decay_steps)
        return self.epsilon_start + (self.epsilon_end - self.epsilon_start) * progress

    def get_action(self, step):
        eps = self._current_epsilon(step)
        if np.random.random() < eps:
            return np.random.randint(self.num_arms)
        else:
            return np.argmax(self.q_values)

    def update(self, action, reward):
        self.arm_counts[action] += 1
        # Incremental mean update
        self.q_values[action] += (reward - self.q_values[action]) / self.arm_counts[action]

    def reset(self):
        self.q_values = np.full(self.num_arms, 5000.0)
        self.arm_counts = np.zeros(self.num_arms)


class UCBAgent:
    """Strategy 3B: UCB
    
    Fixes:
    - c reduced from 500 to 2.0 (standard theoretical value)
    - Optimistic initialisation for untried arms
    """
    def __init__(self, price_arms, c=2.0):
        self.price_arms = price_arms
        self.num_arms = len(price_arms)
        self.c = c
        self.q_values = np.zeros(self.num_arms)
        self.arm_counts = np.zeros(self.num_arms)

    def get_action(self, step):
        # Force-try each arm once first
        for i in range(self.num_arms):
            if self.arm_counts[i] == 0:
                return i

        total = np.sum(self.arm_counts)
        ucb_values = self.q_values + self.c * np.sqrt(
            (2 * np.log(total)) / self.arm_counts
        )
        return np.argmax(ucb_values)

    def update(self, action, reward):
        self.arm_counts[action] += 1
        self.q_values[action] += (reward - self.q_values[action]) / self.arm_counts[action]

    def reset(self):
        self.q_values = np.zeros(self.num_arms)
        self.arm_counts = np.zeros(self.num_arms)


# ==========================================
# 2. Simulation Runner (Episodic)
# ==========================================
def run_simulation(agent_class, kwargs, num_episodes=50, is_regression=False):
    env = gym.make('RealisticDemandPricingEnv-v0')
    env = env.unwrapped          # access attributes directly
    env.demand_model = 'logit'
    env.use_reference_price = True

    # Discretize the action space for the baselines
    min_p, max_p = env.action_space.low[0], env.action_space.high[0]
    num_arms = 10
    price_arms = np.linspace(min_p, max_p, num_arms)

    agent = agent_class(price_arms, **kwargs)

    global_step = 0
    total_revenues = []       # Revenue per episode
    arm_pulls = np.zeros(num_arms)
    step_rewards = []
    regrets = []

    for ep in range(num_episodes):
        obs, info = env.reset()
        done = False
        ep_revenue = 0

        while not done:
            action_idx = agent.get_action(global_step)
            arm_pulls[action_idx] += 1

            price = price_arms[action_idx]
            obs, reward, terminated, truncated, info = env.step(np.array([price]))
            done = terminated or truncated

            if is_regression:
                agent.update(action_idx, reward, info["actual_demand"])
            else:
                agent.update(action_idx, reward)

            ep_revenue += reward
            step_rewards.append(reward)

            optimal = env.compute_oracle_revenue(price_arms)
            regrets.append(optimal - reward)

            global_step += 1

        total_revenues.append(ep_revenue)

    return step_rewards, regrets, arm_pulls, total_revenues, price_arms


def main():
    num_episodes = 50  # More episodes → more steps for bandits to converge

    print("Running simulations on RealisticDemandPricingEnv...")

    results = {
        "Static (Middle Arm)": run_simulation(
            StaticPricingAgent, {}, num_episodes
        ),
        "Regression (Periodic Refit)": run_simulation(
            RegressionPricingAgent,
            {"exploration_steps": 200, "refit_interval": 100},
            num_episodes,
            is_regression=True,
        ),
        "Epsilon-Greedy (Decaying)": run_simulation(
            EpsilonGreedyAgent,
            {"epsilon_start": 0.3, "epsilon_end": 0.05, "decay_steps": 500},
            num_episodes,
        ),
        "UCB (c=2.0)": run_simulation(
            UCBAgent, {"c": 2.0}, num_episodes
        ),
    }

    # ==========================================
    # 3. Plotting
    # ==========================================
    fig, axs = plt.subplots(2, 2, figsize=(15, 12))

    # 1. Episode Total Revenue
    for name, (_, _, _, ep_revenues, _) in results.items():
        axs[0, 0].plot(ep_revenues, label=name, marker='o', markersize=3)
    axs[0, 0].set_title("Total Revenue per Episode")
    axs[0, 0].set_xlabel("Episode")
    axs[0, 0].set_ylabel("Revenue")
    axs[0, 0].legend()

    # 2. Cumulative Revenue over Steps
    for name, (step_rewards, _, _, _, _) in results.items():
        axs[0, 1].plot(np.cumsum(step_rewards), label=name)
    axs[0, 1].set_title("Cumulative Revenue across all Steps")
    axs[0, 1].set_xlabel("Total Time Steps")
    axs[0, 1].set_ylabel("Total Revenue")
    axs[0, 1].legend()

    # 3. Cumulative Regret over Steps
    for name, (_, regrets, _, _, _) in results.items():
        axs[1, 0].plot(np.cumsum(regrets), label=name)
    axs[1, 0].set_title("Cumulative Regret (vs Oracle)")
    axs[1, 0].set_xlabel("Total Time Steps")
    axs[1, 0].set_ylabel("Cumulative Regret")
    axs[1, 0].legend()

    # 4. Price Selection Frequency
    bar_width = 0.2
    price_arms = list(results.values())[0][4]
    x = np.arange(len(price_arms))

    for i, (name, (_, _, arm_pulls, _, _)) in enumerate(results.items()):
        axs[1, 1].bar(x + i * bar_width, arm_pulls, width=bar_width, label=name)

    axs[1, 1].set_title("Price Selection Frequency")
    axs[1, 1].set_xlabel("Price Arm")
    axs[1, 1].set_ylabel("Selection Count")
    axs[1, 1].set_xticks(x + bar_width * 1.5)
    axs[1, 1].set_xticklabels([f"${p:.0f}" for p in price_arms], rotation=45)
    axs[1, 1].legend()

    plt.tight_layout()
    plt.savefig("baselines_complex_results.png", dpi=150)
    print("Saved simulation plot to 'baselines_complex_results.png'")


if __name__ == "__main__":
    main()