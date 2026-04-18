import numpy as np
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression
import gymnasium as gym
from complex_env import RealisticDemandPricingEnv

try:
    gym.envs.registration.register(
        id='RealisticDemandPricingEnv-v0',
        entry_point='complex_env:RealisticDemandPricingEnv',
    )
except gym.error.Error:
    pass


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

    def update(self, action, reward, **kwargs):
        pass

    def reset(self):
        pass


class RegressionPricingAgent:
    """Strategy 2: Regression-Based Pricing

    - Explores randomly for a warm-up phase
    - Periodically refits a linear demand model on a sliding window
    - Still fundamentally limited: linear model for logit demand
    """
    def __init__(self, price_arms, exploration_steps=150, refit_interval=80):
        self.price_arms = price_arms
        self.num_arms = len(price_arms)
        self.exploration_steps = exploration_steps
        self.refit_interval = refit_interval
        self.history_prices = []
        self.history_demands = []
        self.best_arm_idx = self.num_arms // 2
        self.model_fitted = False
        self.steps_since_fit = 0

    def get_action(self, step):
        if step < self.exploration_steps:
            return np.random.randint(self.num_arms)
        else:
            if not self.model_fitted or self.steps_since_fit >= self.refit_interval:
                self.fit_model()
                self.steps_since_fit = 0
            return self.best_arm_idx

    def update(self, action, reward, demand=None, **kwargs):
        if demand is not None:
            self.history_prices.append(self.price_arms[action])
            self.history_demands.append(demand)
        self.steps_since_fit += 1

    def fit_model(self):
        window = 250
        prices = np.array(self.history_prices[-window:])
        demands = np.array(self.history_demands[-window:])

        if len(set(prices)) > 2:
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
    """Strategy 3A: Epsilon-Greedy with decaying epsilon.

    - Optimistic initialisation to encourage trying all arms
    - Decaying epsilon: aggressive exploration early, exploitation later
    - Exponential recency-weighted average for non-stationary tracking
    """
    def __init__(self, price_arms, epsilon_start=0.4, epsilon_end=0.05,
                 decay_steps=800, alpha=0.1):
        self.price_arms = price_arms
        self.num_arms = len(price_arms)
        self.epsilon_start = epsilon_start
        self.epsilon_end = epsilon_end
        self.decay_steps = decay_steps
        self.alpha = alpha
        self.q_values = np.full(self.num_arms, 3000.0)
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

    def update(self, action, reward, **kwargs):
        self.arm_counts[action] += 1
        self.q_values[action] += self.alpha * (reward - self.q_values[action])

    def reset(self):
        self.q_values = np.full(self.num_arms, 3000.0)
        self.arm_counts = np.zeros(self.num_arms)


class UCBAgent:
    """Strategy 3B: UCB with non-stationary adaptation.

    - Exponential recency-weighted average for Q-values
    - Exploration bonus scaled by reward magnitude
    """
    def __init__(self, price_arms, c=2.0, alpha=0.1):
        self.price_arms = price_arms
        self.num_arms = len(price_arms)
        self.c = c
        self.alpha = alpha
        self.q_values = np.zeros(self.num_arms)
        self.arm_counts = np.zeros(self.num_arms)

    def get_action(self, step):
        for i in range(self.num_arms):
            if self.arm_counts[i] == 0:
                return i

        total = np.sum(self.arm_counts)
        reward_scale = max(np.max(self.q_values), 1.0)
        ucb_values = self.q_values + self.c * reward_scale * np.sqrt(
            np.log(total) / self.arm_counts
        )
        return np.argmax(ucb_values)

    def update(self, action, reward, **kwargs):
        self.arm_counts[action] += 1
        self.q_values[action] += self.alpha * (reward - self.q_values[action])

    def reset(self):
        self.q_values = np.zeros(self.num_arms)
        self.arm_counts = np.zeros(self.num_arms)


# ==========================================
# 2. Simulation Runner
# ==========================================
def run_simulation(agent_class, kwargs, num_episodes=50, is_regression=False):
    env = gym.make('RealisticDemandPricingEnv-v0')
    env = env.unwrapped
    env.demand_model = 'logit'
    env.use_reference_price = True

    min_p, max_p = env.action_space.low[0], env.action_space.high[0]
    num_arms = 15
    price_arms = np.linspace(min_p, max_p, num_arms)

    agent = agent_class(price_arms, **kwargs)

    global_step = 0
    step_rewards = []
    regrets = []
    arm_pulls = np.zeros(num_arms)
    total_revenues = []
    ep_lengths = []
    ep_revenues_per_step = []

    for ep in range(num_episodes):
        obs, info = env.reset()
        done = False
        ep_revenue = 0
        ep_steps = 0

        while not done:
            action_idx = agent.get_action(global_step)
            arm_pulls[action_idx] += 1

            price = price_arms[action_idx]
            obs, reward, terminated, truncated, info = env.step(np.array([price]))
            done = terminated or truncated

            # Unified update call — regression agent uses demand kwarg
            if is_regression:
                agent.update(action_idx, reward, demand=info["actual_demand"])
            else:
                agent.update(action_idx, reward)

            ep_revenue += reward
            ep_steps += 1
            step_rewards.append(reward)

            optimal = env.compute_oracle_revenue(price_arms)
            regrets.append(optimal - reward)

            global_step += 1

        total_revenues.append(ep_revenue)
        ep_lengths.append(ep_steps)
        ep_revenues_per_step.append(ep_revenue / max(ep_steps, 1))

    # Return everything as a dict for clarity
    return {
        "step_rewards": step_rewards,
        "regrets": regrets,
        "arm_pulls": arm_pulls,
        "total_revenues": total_revenues,
        "price_arms": price_arms,
        "ep_lengths": ep_lengths,
        "ep_revenues_per_step": ep_revenues_per_step,
    }


def main():
    num_episodes = 50

    print("Running simulations on RealisticDemandPricingEnv (v3)...")

    results = {}
    results["Static (Middle Arm)"] = run_simulation(
        StaticPricingAgent, {}, num_episodes
    )
    results["Regression (Periodic Refit)"] = run_simulation(
        RegressionPricingAgent,
        {"exploration_steps": 150, "refit_interval": 80},
        num_episodes,
        is_regression=True,
    )
    results["Epsilon-Greedy (Decaying)"] = run_simulation(
        EpsilonGreedyAgent,
        {"epsilon_start": 0.4, "epsilon_end": 0.05, "decay_steps": 800, "alpha": 0.1},
        num_episodes,
    )
    results["UCB (c=2.0)"] = run_simulation(
        UCBAgent, {"c": 2.0, "alpha": 0.1}, num_episodes
    )

    # ==========================================
    # 3. Plotting — beautified
    # ==========================================
    price_arms = list(results.values())[0]["price_arms"]

    # Color palette
    colors = {
        "Static (Middle Arm)": "#3498db",
        "Regression (Periodic Refit)": "#e67e22",
        "Epsilon-Greedy (Decaying)": "#2ecc71",
        "UCB (c=2.0)": "#e74c3c",
    }
    alphas_fill = 0.15

    plt.rcParams.update({
        'figure.facecolor': 'white',
        'axes.facecolor': '#fafafa',
        'axes.grid': True,
        'grid.alpha': 0.3,
        'grid.linestyle': '--',
        'font.size': 12,
        'axes.titlesize': 16,
        'axes.titleweight': 'bold',
        'axes.labelsize': 13,
    })

    # 1. Episode Total Revenue (shaded area)
    fig1, ax1 = plt.subplots(figsize=(11, 6))
    for name, r in results.items():
        y = r["total_revenues"]
        x = range(len(y))
        ax1.plot(x, y, label=name, color=colors[name], linewidth=2, marker='o', markersize=3)
        ax1.fill_between(x, 0, y, color=colors[name], alpha=alphas_fill)
    ax1.axhline(y=0, color='black', linewidth=0.8, linestyle='-')
    ax1.set_title("Total Revenue per Episode")
    ax1.set_xlabel("Episode")
    ax1.set_ylabel("Revenue ($)")
    ax1.legend(framealpha=0.9, loc='lower left')
    fig1.tight_layout()
    fig1.savefig("plot1_episode_revenue.png", dpi=150)
    plt.close(fig1)

    # 2. Cumulative Revenue over Steps (log-symlog scale for negative values)
    fig2, ax2 = plt.subplots(figsize=(11, 6))
    for name, r in results.items():
        y = np.cumsum(r["step_rewards"])
        x = range(len(y))
        ax2.plot(x, y, label=name, color=colors[name], linewidth=2)
        ax2.fill_between(x, 0, y, color=colors[name], alpha=alphas_fill)
    ax2.set_yscale('symlog', linthresh=1e4)
    ax2.axhline(y=0, color='black', linewidth=0.8, linestyle='-')
    ax2.set_title("Cumulative Revenue across all Steps")
    ax2.set_xlabel("Total Time Steps")
    ax2.set_ylabel("Total Revenue ($) — symlog scale")
    ax2.legend(framealpha=0.9)
    fig2.tight_layout()
    fig2.savefig("plot2_cumulative_revenue.png", dpi=150)
    plt.close(fig2)

    # 3. Cumulative Regret over Steps (log y-axis)
    fig3, ax3 = plt.subplots(figsize=(11, 6))
    for name, r in results.items():
        y = np.cumsum(r["regrets"])
        x = range(len(y))
        ax3.plot(x, y, label=name, color=colors[name], linewidth=2)
        ax3.fill_between(x, 0, y, color=colors[name], alpha=alphas_fill)
    ax3.set_yscale('symlog', linthresh=1e4)
    ax3.set_title("Cumulative Regret (vs Oracle)")
    ax3.set_xlabel("Total Time Steps")
    ax3.set_ylabel("Cumulative Regret — symlog scale")
    ax3.legend(framealpha=0.9)
    fig3.tight_layout()
    fig3.savefig("plot3_cumulative_regret.png", dpi=150)
    plt.close(fig3)

    # 4. Price Selection Frequency (log y-axis)
    fig4, ax4 = plt.subplots(figsize=(11, 6))
    bar_width = 0.18
    x = np.arange(len(price_arms))
    for i, (name, r) in enumerate(results.items()):
        pulls = r["arm_pulls"]
        # Replace 0 with NaN so log scale doesn't choke
        pulls_plot = np.where(pulls > 0, pulls, np.nan)
        ax4.bar(x + i * bar_width, pulls_plot, width=bar_width,
                label=name, color=colors[name], edgecolor='white', linewidth=0.5)
    ax4.set_yscale('log')
    ax4.set_title("Price Selection Frequency")
    ax4.set_xlabel("Price Arm")
    ax4.set_ylabel("Selection Count — log scale")
    ax4.set_xticks(x + bar_width * 1.5)
    ax4.set_xticklabels([f"${p:.0f}" for p in price_arms], rotation=45)
    ax4.legend(framealpha=0.9)
    fig4.tight_layout()
    fig4.savefig("plot4_price_frequency.png", dpi=150)
    plt.close(fig4)

    # 5. Revenue per Step (shaded area)
    fig5, ax5 = plt.subplots(figsize=(11, 6))
    for name, r in results.items():
        y = r["ep_revenues_per_step"]
        x = range(len(y))
        ax5.plot(x, y, label=name, color=colors[name], linewidth=2, marker='o', markersize=3)
        ax5.fill_between(x, 0, y, color=colors[name], alpha=alphas_fill)
    ax5.axhline(y=0, color='black', linewidth=0.8, linestyle='-')
    ax5.set_title("Revenue per Step (Daily Efficiency)")
    ax5.set_xlabel("Episode")
    ax5.set_ylabel("Revenue / Step ($)")
    ax5.legend(framealpha=0.9)
    fig5.tight_layout()
    fig5.savefig("plot5_revenue_per_step.png", dpi=150)
    plt.close(fig5)

    # 6. Episode Length (shaded area)
    fig6, ax6 = plt.subplots(figsize=(11, 6))
    for name, r in results.items():
        y = r["ep_lengths"]
        x = range(len(y))
        ax6.plot(x, y, label=name, color=colors[name], linewidth=2, marker='s', markersize=3)
        ax6.fill_between(x, 0, y, color=colors[name], alpha=alphas_fill)
    ax6.axhline(y=200, color='gray', linewidth=1.5, linestyle='--', alpha=0.7, label='Max steps (timeout)')
    ax6.set_title("Episode Length (Inventory Turnover Speed)")
    ax6.set_xlabel("Episode")
    ax6.set_ylabel("Steps to Finish")
    ax6.legend(framealpha=0.9)
    fig6.tight_layout()
    fig6.savefig("plot6_episode_length.png", dpi=150)
    plt.close(fig6)

    print("Saved 6 beautified plots:")
    print("  plot1_episode_revenue.png")
    print("  plot2_cumulative_revenue.png")
    print("  plot3_cumulative_regret.png")
    print("  plot4_price_frequency.png")
    print("  plot5_revenue_per_step.png")
    print("  plot6_episode_length.png")


if __name__ == "__main__":
    main()