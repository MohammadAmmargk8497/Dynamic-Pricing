import numpy as np
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression
import gymnasium as gym
from complex_env import RealisticDemandPricingEnv

# Register the environment if not already registered
gym.envs.registration.register(
    id='RealisticDemandPricingEnv-v0',
    entry_point='complex_env:RealisticDemandPricingEnv',
)

# ==========================================
# 1. Strategies
# ==========================================

class StaticPricingAgent:
    """Strategy 1: Static Pricing (Grid Search)"""
    def __init__(self, price_arms):
        self.price_arms = price_arms
        # To find the true best static price, we would need to simulate all arms.
        # For simplicity, we just pick the middle price or random if not given optimal. 
        # In this complex env, demand is dynamic. We'll simulate finding it empirically or just guess.
        # Let's start with a random arm to represent a naive static choice, 
        # or we could evaluate them. We'll just pick a moderate price index.
        self.best_arm_idx = len(price_arms) // 2
        
    def get_action(self, step):
        return self.best_arm_idx
    
    def update(self, action, reward):
        pass
    def reset(self):
        pass

class RegressionPricingAgent:
    """Strategy 2: Regression-Based Pricing"""
    def __init__(self, price_arms, exploration_steps=100):
        self.price_arms = price_arms
        self.num_arms = len(price_arms)
        self.exploration_steps = exploration_steps
        self.history_prices = []
        self.history_demands = []
        self.best_arm_idx = 0
        self.model_fitted = False
        
    def get_action(self, step):
        if step < self.exploration_steps:
            return np.random.randint(self.num_arms)
        else:
            if not self.model_fitted:
                self.fit_model()
            return self.best_arm_idx
            
    def update(self, action, reward, demand):
        if len(self.history_prices) < self.exploration_steps:
            self.history_prices.append(self.price_arms[action])
            self.history_demands.append(demand)
            
    def fit_model(self):
        # We need enough variation
        if len(set(self.history_prices)) > 1:
            X = np.array(self.history_prices).reshape(-1, 1)
            y = np.array(self.history_demands)
            model = LinearRegression()
            model.fit(X, y)
            
            hat_a = model.intercept_
            hat_b = -model.coef_[0]
            
            expected_revenues = []
            for p in self.price_arms:
                pred_demand = max(0, hat_a - hat_b * p)
                expected_revenues.append(p * pred_demand)
                
            self.best_arm_idx = np.argmax(expected_revenues)
        else:
            self.best_arm_idx = np.random.randint(self.num_arms)
        self.model_fitted = True
    

class EpsilonGreedyAgent:
    """Strategy 3A: Bandit - Epsilon-Greedy"""
    def __init__(self, price_arms, epsilon=0.1):
        self.price_arms = price_arms
        self.num_arms = len(price_arms)
        self.epsilon = epsilon
        self.q_values = np.zeros(self.num_arms)
        self.arm_counts = np.zeros(self.num_arms)
        
    def get_action(self, step):
        if np.random.random() < self.epsilon:
            return np.random.randint(self.num_arms)
        else:
            return np.argmax(self.q_values)
            
    def update(self, action, reward):
        self.arm_counts[action] += 1
        self.q_values[action] += (reward - self.q_values[action]) / self.arm_counts[action]
    
    def reset(self):
        self.q_values = np.zeros(self.num_arms)
        self.arm_counts = np.zeros(self.num_arms)

class UCBAgent:
    """Strategy 3B: Bandit - UCB"""
    def __init__(self, price_arms, c=1.0):
        self.price_arms = price_arms
        self.num_arms = len(price_arms)
        self.c = c 
        self.q_values = np.zeros(self.num_arms)
        self.arm_counts = np.zeros(self.num_arms)
        
    def get_action(self, step):
        if step < self.num_arms:
            return step
            
        ucb_values = np.zeros(self.num_arms)
        for i in range(self.num_arms):
            if self.arm_counts[i] == 0:
                ucb_values[i] = float('inf')
            else:
                exploration_term = self.c * np.sqrt((2 * np.log(step + 1)) / self.arm_counts[i])
                ucb_values[i] = self.q_values[i] + exploration_term
                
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
    env.demand_model = 'logit'
    env.use_reference_price = True
    # We discretize the action space for the baselines
    min_p, max_p = env.action_space.low[0], env.action_space.high[0]
    num_arms = 10
    price_arms = np.linspace(min_p, max_p, num_arms)
    
    agent = agent_class(price_arms, **kwargs)
    
    global_step = 0
    total_revenues = [] # Revenue per episode
    
    arm_pulls = np.zeros(num_arms)
    step_rewards = []
    
    # Estimate an optimal revenue for regret calculation (empirical max possible per step approx)
    # This is rough because true optimal is dynamic
    estimated_optimal_daily_revenue = 1500 
    regrets = []

    for ep in range(num_episodes):
        obs, info = env.reset()
        done = False
        ep_revenue = 0
        
        
        while not done:
            action_idx = agent.get_action(global_step)
            arm_pulls[action_idx] += 1
            
            # Map discrete action to continuous environment action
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
    num_episodes = 20  # Total 20 * 50 = 1000 steps roughly
    
    print("Running simulations on ComplexDynamicPricingEnv...")
    
    results = {
        "Static (Middle Arm)": run_simulation(StaticPricingAgent, {}, num_episodes),
        "Regression (Explore 100)": run_simulation(RegressionPricingAgent, {"exploration_steps": 100}, num_episodes, is_regression=True),
        "Epsilon-Greedy (eps=0.1)": run_simulation(EpsilonGreedyAgent, {"epsilon": 0.1}, num_episodes),
        "UCB": run_simulation(UCBAgent, {"c": 500.0}, num_episodes)
    }
    
    # ==========================================
    # 3. Plotting
    # ==========================================
    fig, axs = plt.subplots(2, 2, figsize=(15, 12))
    
    # 1. Episode Total Revenue
    for name, (_, _, _, ep_revenues, _) in results.items():
        axs[0, 0].plot(ep_revenues, label=name, marker='o', markersize=3)
    axs[0, 0].set_title("Total Revenue vs Episode")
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
    axs[1, 0].set_title("Cumulative Regret (vs Static Estimate)")
    axs[1, 0].set_xlabel("Total Time Steps")
    axs[1, 0].set_ylabel("Cumulative Regret")
    axs[1, 0].legend()
    
    # 4. Price Selection Frequency
    bar_width = 0.2
    price_arms = list(results.values())[0][4]
    x = np.arange(len(price_arms))
    
    for i, (name, (_, _, arm_pulls, _, _)) in enumerate(results.items()):
        axs[1, 1].bar(x + i*bar_width, arm_pulls, width=bar_width, label=name)
        
    axs[1, 1].set_title("Price Selection Frequency")
    axs[1, 1].set_xlabel("Price Arm Index")
    axs[1, 1].set_ylabel("Selection Count")
    axs[1, 1].set_xticks(x + bar_width * 1.5)
    axs[1, 1].set_xticklabels([f"${p:.0f}" for p in price_arms], rotation=45)
    axs[1, 1].legend()
    
    plt.tight_layout()
    plt.savefig("baselines_complex_results.png")
    print("Saved simulation plot to 'baselines_complex_results.png'")

if __name__ == "__main__":
    main()
