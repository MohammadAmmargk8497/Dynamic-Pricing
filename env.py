import numpy as np
import matplotlib.pyplot as plt

# Reproducibility
np.random.seed(42)

# -----------------------------
# Market Parameters
# -----------------------------
a = 100        # Base demand (intercept)
b = 2          # Price sensitivity
noise_std = 5  # Demand randomness

# Discrete price levels (arms)
prices = np.linspace(1, 50, 50)

# True demand function (stochastic)
def demand(price):
    noise = np.random.normal(0, noise_std)
    return max(a - b * price + noise, 0)

# Expected demand (no noise)
expected_demand = a - b * prices

# Expected revenue
expected_revenue = prices * expected_demand

# -----------------------------
# Plot Demand Curve
# -----------------------------
plt.figure()
plt.plot(prices, expected_demand)
plt.xlabel("Price")
plt.ylabel("Expected Demand")
plt.title("Simulated Market Demand Curve")
plt.show()

# Theoretical Optimal Price
optimal_price = a / (2 * b)
optimal_revenue = optimal_price * (a - b * optimal_price)

print("Theoretical Optimal Price:", round(optimal_price, 2))
print("Theoretical Maximum Revenue:", round(optimal_revenue, 2)) 