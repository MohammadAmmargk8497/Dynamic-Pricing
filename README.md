# Dynamic Pricing with Reinforcement Learning

A comparative study of pricing strategies — from static baselines to multi-armed bandits to deep RL (PPO) — in a simulated market with competitor dynamics, inventory constraints, and holding costs.

---

## Table of Contents

- [Overview](#overview)
- [Environment](#environment)
  - [Simple Environment](#simple-environment-envpy)
  - [Realistic Environment (v3)](#realistic-environment-v3-complex_envpy)
- [Pricing Strategies](#pricing-strategies)
  - [Static Pricing](#1-static-pricing)
  - [Regression-Based Pricing](#2-regression-based-pricing)
  - [ε-Greedy Bandit](#3-ε-greedy-bandit-decaying)
  - [UCB Bandit](#4-ucb-upper-confidence-bound)
  - [PPO (Deep RL)](#5-ppo-deep-rl)
- [Results](#results)
- [Getting Started](#getting-started)
- [Project Structure](#project-structure)

---

## Overview

The goal of this project is to find the **optimal dynamic pricing policy** that maximises revenue in a non-stationary market. We model demand as a function of price, competitor behavior and seasonality, then compare five progressively sophisticated strategies:

| Strategy | Type | Explores? | Adapts to Change? |
|---|---|---|---|
| Static Pricing | Fixed rule | ✗ | ✗ |
| Regression | Supervised ML | Initial only | Periodic refit |
| ε-Greedy | Bandit | Decaying ε | Exponential average |
| UCB | Bandit | Confidence-based | Exponential average |
| PPO | Deep RL | Policy gradient | Neural network |

---

## Environment

### Simple Environment (`env.py`)

A minimal script that defines a **linear demand model** for quick prototyping:

$$D(p) = a - bp + \varepsilon, \quad R(p) = p \cdot D(p)$$

- Parameters: `a = 100`, `b = 2`, noise `σ = 5`
- Theoretical optimal price: `$25.00`  →  max revenue: `$1,250`
- Plots the demand curve and prints the optimal solution.

### Realistic Environment v3 (`complex_env.py`)

A full **Gymnasium** environment (`RealisticDemandPricingEnv`) with rich market dynamics:

#### Demand Models

| Model | Formula | Key Behavior |
|---|---|---|
| **Linear** | `D = a − β·p + competitor_effect` | Simple, unbounded |
| **Logit** | `D = D_max · σ(−β·(p − p_ref)) · comp · season` | S-shaped, saturating at 300 units |
| **Exponential** | `D = D_max · exp(−β·p) · comp · season` | Constant elasticity |

#### Market Features

- **Inventory**: 5,000 units; episode ends when stock runs out or after 200 steps
- **Holding Cost**: `$0.50` per unsold unit per step — encourages aggressive selling
- **Competitor**: Random-walk pricing (σ = 1.0) with bounded influence (`exp(clip(diff, −3, 3))`)
- **Seasonality**: Sinusoidal demand multiplier `1.0 ± 0.3`
- **Reference Price**: Slow exponential smoothing (α = 0.05) for customer memory
- **Noise**: Poisson (default) or Normal

#### Observation Space (3D, normalized to [0,1])

| Dimension | Meaning |
|---|---|
| 0 | Inventory remaining / initial |
| 1 | Time remaining / max steps |
| 2 | Competitor price (normalized) |

#### Action Space

Continuous: price ∈ [$5, $50]

#### Reward

```
reward = (sales × price) − (holding_cost × remaining_inventory)
```

This shapes the agent to **sell quickly** rather than hoard stock at high prices.

#### v3 Tuning Changes

| Parameter | Old | New | Rationale |
|---|---|---|---|
| `initial_inventory` | 200 | 5,000 | Longer horizon before stockout |
| `max_steps` | 2,000 | 200 | Faster episodes for bandit experiments |
| `min_price` | $1 | $5 | Eliminates unrealistically cheap prices |
| `price_sensitivity` | 3.0 | 1.5 | Smoother logit transition |
| `competitor_sensitivity` | 2.5 | 1.0 | Prevents demand explosions |
| `max_demand` | 2.5× base | 300 | Fixed, reasonable cap |
| `reference_price_alpha` | 0.30 | 0.05 | Slower customer memory |
| `competitor walk σ` | 2.0 | 1.0 | Less chaotic market |
| `holding_cost` | — | $0.50 | **New**: penalises unsold inventory |
| `MAX_EXPECTED_DEMAND` | — | 5,000 | **New**: hard cap prevents overflow |

---

## Pricing Strategies

### 1. Static Pricing

Always selects the **middle price arm** (≈ $27). Cannot adapt. Serves as the baseline.

### 2. Regression-Based Pricing

- **Explores** randomly for the first 150 steps to collect data
- Fits a **linear regression** (`demand ~ price`) on a sliding window of 250 observations
- **Periodically refits** every 80 steps (unlike the original one-shot fit)
- Fundamentally limited: linear model cannot capture logit demand shape

### 3. ε-Greedy Bandit (Decaying)

- **Optimistic initialisation** (Q₀ = 3,000) to force initial exploration of all arms
- **Decaying ε**: starts at 0.4 → decays linearly to 0.05 over 800 steps
- **Exponential recency-weighted average** (α = 0.1) for Q-value updates — tracks non-stationary rewards

### 4. UCB (Upper Confidence Bound)

- Exploration bonus **scaled by reward magnitude**: `c · max(Q) · √(ln(n) / nᵢ)`
- Same exponential recency-weighted Q-updates (α = 0.1)
- `c = 2.0` balances exploration–exploitation

### 5. PPO (Deep RL)

- **Proximal Policy Optimization** via [Stable Baselines 3](https://github.com/DLR-RM/stable-baselines3)
- `MlpPolicy` (feed-forward neural network)
- Trained for **1,000,000 timesteps** across 4 vectorised environments
- Acts on the **raw continuous** action space (no discretisation)
- Trained on `demand_model='linear'`; saved model: `ppo_dynamic_pricing.zip`

---

## Results

The baselines are evaluated on the **logit demand model with reference pricing** over **50 episodes** (≈ 10,000 steps total), using **15 discrete price arms** from $5 to $50.

### Episode Revenue
Shows total revenue (after holding costs) per episode for each strategy:

![Episode Revenue](plot1_episode_revenue.png)

### Cumulative Revenue
Running total of rewards across all steps (symlog scale to handle negative holding-cost episodes):

![Cumulative Revenue](plot2_cumulative_revenue.png)

### Cumulative Regret
Gap between each strategy and the per-step oracle revenue:

![Cumulative Regret](plot3_cumulative_regret.png)

### Price Selection Frequency
Which price arms each strategy explored (log scale):

![Price Frequency](plot4_price_frequency.png)

### Revenue per Step (Daily Efficiency)
Average revenue earned per time step in each episode — measures pricing quality independent of episode length:

![Revenue per Step](plot5_revenue_per_step.png)

### Episode Length
How many steps each strategy took to exhaust inventory or reach the time limit:

![Episode Length](plot6_episode_length.png)

### PPO Agent Trajectory
A single test episode showing the trained PPO agent's pricing, sales, and inventory depletion:

![PPO Results](ppo_results.png)

---

## Getting Started

### Prerequisites

```bash
pip install numpy matplotlib scikit-learn gymnasium stable-baselines3
```

### Run Baselines Comparison

```bash
python baselines.py
```

Generates 6 plots (`plot1_*.png` … `plot6_*.png`) comparing the 4 classical strategies.

### Train PPO Agent

```bash
python ppo_agent.py
```

Trains a PPO agent for 1M steps, saves the model to `ppo_dynamic_pricing.zip`, and generates `ppo_results.png`.

### Quick Smoke Test

```bash
python test_complex_env.py
```

> **Note:** This file references the old class name `ComplexDynamicPricingEnv`. Update the import to `RealisticDemandPricingEnv` before running.

---

## Project Structure

```
Dynamic Pricing/
├── README.md                        ← You are here
├── project.md                       ← Original 6-step project plan
│
├── env.py                           ← Simple linear demand script
├── complex_env.py                   ← Gymnasium environment (v3)
├── baselines.py                     ← 4 classical strategies + sim runner + plots
├── ppo_agent.py                     ← PPO training & evaluation (SB3)
├── test_complex_env.py              ← Random-agent smoke test
│
├── ppo_dynamic_pricing.zip          ← Saved PPO model weights
├── ppo_pricing_tensorboard/         ← TensorBoard logs from PPO training
│
├── plot1_episode_revenue.png        ← Baselines: revenue per episode
├── plot2_cumulative_revenue.png     ← Baselines: cumulative revenue
├── plot3_cumulative_regret.png      ← Baselines: cumulative regret
├── plot4_price_frequency.png        ← Baselines: arm selection histogram
├── plot5_revenue_per_step.png       ← Baselines: daily efficiency
├── plot6_episode_length.png         ← Baselines: inventory turnover
├── ppo_results.png                  ← PPO single-episode trajectory
├── simulation_results.png           ← Random agent test output
├── baselines_results.png            ← Legacy baseline plot (v1)
└── baselines_complex_results.png    ← Legacy baseline plot (v2)
```

---

## Key Takeaways

1. **Holding costs change the game.** Without them, hoarding inventory at high prices is viable. With `$0.50/unit/step`, agents are pressured to sell aggressively — revealing the exploration-exploitation tradeoff more clearly.

2. **Bandit methods outperform regression** in non-stationary environments because they continuously adapt, while the regression agent's linear model cannot capture the logit demand curve.

3. **UCB's structured exploration** tends to converge faster than ε-greedy by focusing on under-explored arms with high uncertainty, rather than exploring uniformly at random.

4. **PPO can learn directly on the continuous action space**, avoiding the discretisation needed by bandit methods, though it requires significantly more training steps.

---

*Built with [Gymnasium](https://gymnasium.farama.org/) and [Stable Baselines 3](https://stable-baselines3.readthedocs.io/).*
