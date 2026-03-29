import gymnasium as gym
from gymnasium.envs.registration import register
import matplotlib.pyplot as plt
from complex_env import ComplexDynamicPricingEnv

# Register the environment
register(
    id='ComplexDynamicPricing-v0',
    entry_point='complex_env:ComplexDynamicPricingEnv',
)

def run_random_agent():
    # Initialize the environment
    env = gym.make('ComplexDynamicPricing-v0')
    
    obs, info = env.reset()
    
    total_reward = 0
    history = {"prices": [], "sales": [], "competitor": [], "inventory": [], "revenue": []}
    
    done = False
    print("--- Starting Random Agent Simulation ---")
    while not done:
        # Agent takes a random pricing action from the valid space
        action = env.action_space.sample() 
        obs, reward, terminated, truncated, info = env.step(action)
        
        done = terminated or truncated
        total_reward += reward
        
        history["prices"].append(info["price"])
        history["sales"].append(info["sales"])
        history["competitor"].append(info["competitor_price"])
        history["inventory"].append(info["inventory"])
        history["revenue"].append(info["revenue"])

    print(f"Simulation Finished. Total Revenue: ${total_reward:.2f}")
    
    # Plot results
    fig, axs = plt.subplots(3, 1, figsize=(10, 12))
    
    steps = range(len(history["prices"]))
    
    # Prices
    axs[0].plot(steps, history["prices"], label="Our Price", marker='o')
    axs[0].plot(steps, history["competitor"], label="Competitor Price", linestyle='--')
    axs[0].set_ylabel("Price ($)")
    axs[0].set_title("Pricing Dynamics")
    axs[0].legend()
    
    # Sales and Revenue
    axs[1].bar(steps, history["sales"], color="skyblue", label="Sales Volume")
    axs[1].set_ylabel("Units Sold")
    axs[1].set_title("Sales per Step")
    ax2 = axs[1].twinx()
    ax2.plot(steps, history["revenue"], color="green", marker='^', label="Revenue")
    ax2.set_ylabel("Revenue ($)")
    axs[1].legend(loc="upper left")
    ax2.legend(loc="upper right")
    
    # Inventory depletion over time
    axs[2].plot(steps, history["inventory"], color="red", linewidth=2)
    axs[2].set_ylabel("Remaining Inventory")
    axs[2].set_xlabel("Time Step")
    axs[2].set_title("Inventory Depletion")
    
    plt.tight_layout()
    plt.savefig("simulation_results.png")
    print("Saved simulation plot to 'simulation_results.png'")

if __name__ == "__main__":
    run_random_agent()
