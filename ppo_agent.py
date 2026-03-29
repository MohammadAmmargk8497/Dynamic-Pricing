import gymnasium as gym
import numpy as np
import matplotlib.pyplot as plt
from stable_baselines3 import PPO
from stable_baselines3.common.env_util import make_vec_env
from stable_baselines3.common.evaluation import evaluate_policy
from complex_env import RealisticDemandPricingEnv

# Register the environment
gym.envs.registration.register(
    id='RealisticDemandPricingEnv-v0',
    entry_point='complex_env:RealisticDemandPricingEnv',
)

def main():
    print("Initializing RealisticDemandPricingEnv...")
    
    # Create the environment with the exponential demand model, as requested in previous steps
    # Note: Using the single environment instance for evaluation
    eval_env = gym.make('RealisticDemandPricingEnv-v0')
    eval_env.unwrapped.demand_model = 'linear'
    
    # We use make_vec_env to create vectorized environments for faster training
    env_kwargs = {'demand_model': 'linear'}
    vec_env = make_vec_env('RealisticDemandPricingEnv-v0', n_envs=4, env_kwargs=env_kwargs)
    
    print("Training PPO Agent... this might take a minute.")
    # Initialize PPO model
    # MlpPolicy is a standard feed-forward neural network
    model = PPO("MlpPolicy", vec_env, verbose=1, tensorboard_log="./ppo_pricing_tensorboard/")
    
    # Train the agent
    # 50,000 timesteps is usually enough to see some learning on a simple environment like this
    model.learn(total_timesteps=1000000)
    
    # Save the model
    model.save("ppo_dynamic_pricing")
    print("Model saved to ppo_dynamic_pricing.zip")
    
    # Evaluate the trained model
    print("Evaluating trained model...")
    mean_reward, std_reward = evaluate_policy(model, eval_env, n_eval_episodes=10)
    print(f"Mean reward: {mean_reward:.2f} +/- {std_reward:.2f}")
    
    # Simulate one episode to visualize the policy
    print("Simulating one episode with the trained agent...")
    obs, info = eval_env.reset()
    done = False
    
    history = {"prices": [], "inventory": [], "competitor": [], "revenue": [], "sales": []}
    total_reward = 0
    
    while not done:
        # The model predicts the action based on the observation
        action, _states = model.predict(obs, deterministic=True)
        obs, reward, terminated, truncated, info = eval_env.step(action)
        done = terminated or truncated
        total_reward += reward
        
        # Action is a continuous array, so taking action[0] for the price
        history["prices"].append(info["price"])
        history["inventory"].append(info["inventory"])
        history["competitor"].append(info["competitor_price"])
        history["revenue"].append(reward)
        history["sales"].append(info["sales"])

    print(f"Total Revenue in Test Episode: ${total_reward:.2f}")
    
    # Plot the episode trajectory
    fig, axs = plt.subplots(3, 1, figsize=(10, 12))
    steps = range(len(history["prices"]))
    
    # Plot Prices
    axs[0].plot(steps, history["prices"], label="PPO Price", marker='o')
    axs[0].plot(steps, history["competitor"], label="Competitor Price", linestyle='--')
    axs[0].set_ylabel("Price ($)")
    axs[0].set_title("PPO Pricing Strategy")
    axs[0].legend()
    
    # Plot Sales and Revenue
    axs[1].bar(steps, history["sales"], color="skyblue", label="Sales Volume")
    axs[1].set_ylabel("Units Sold")
    axs[1].set_title("Sales per Step")
    ax2 = axs[1].twinx()
    ax2.plot(steps, history["revenue"], color="green", marker='^', label="Revenue")
    ax2.set_ylabel("Revenue ($)")
    axs[1].legend(loc="upper left")
    ax2.legend(loc="upper right")
    
    # Plot Inventory
    axs[2].plot(steps, history["inventory"], color="red", linewidth=2)
    axs[2].set_ylabel("Remaining Inventory")
    axs[2].set_xlabel("Time Step")
    axs[2].set_title("Inventory Depletion")
    
    plt.tight_layout()
    plt.savefig("ppo_results.png")
    print("Saved simulation plot to 'ppo_results.png'")

if __name__ == "__main__":
    main()
