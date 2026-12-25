import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import yfinance as yf

df = yf.download("NVDA", start="2023-01-01", end="2026-11-25", auto_adjust=False)
price = df["Adj Close"].squeeze()

plt.figure(figsize=(12, 5))
plt.plot(price.index, price.values, label="NVDA Adj Close", color="#76b900", linewidth=1.5)
plt.title("NVIDIA Adjusted Close (2023/01/01 - 2026/11/24)")
plt.legend()
plt.show()

y  = np.log(price.values)
t  = np.arange(len(y))
tc = price.index.get_loc(pd.Timestamp("2026-10-06"))
dt = np.abs(tc - t) + 1e-6

def fit(beta, omega, phi):
    X = np.column_stack([np.ones(len(dt)),
                         dt**beta,
                         dt**beta * np.cos(omega*np.log(dt) + phi)])
    ABC = np.linalg.lstsq(X, y, rcond=None)[0]
    y_hat = X @ ABC
    mae = np.mean(np.abs(y - y_hat))
    return ABC, y_hat, mae

low  = np.array([0.01, 1, 0])
high = np.array([1.0, 25, 2*np.pi])
np.random.seed(0)

pop = np.random.uniform(low, high, (100, 3))
for gen in range(200):
    mae = np.array([fit(*g)[2] for g in pop])
    parents = pop[np.argsort(mae)[:50]]
    i, j = np.random.randint(0, 50, (2, 50))
    w = np.random.rand(50, 1)
    children = w*parents[i] + (1-w)*parents[j]
    children += np.random.normal(0, 0.05, children.shape) * (high-low)
    pop = np.clip(np.vstack([parents, children]), low, high)

mae = np.array([fit(*g)[2] for g in pop])
beta, omega, phi = pop[np.argmin(mae)]
(A, B, C), y_hat, best_mae = fit(beta, omega, phi)

print("tc = 2026-10-06")
print(f"A = {A:.4f}, B = {B:.6f}, C = {C:.6f}")
print(f"β = {beta:.4f}, ω = {omega:.4f}, Φ = {phi:.4f}")
print(f"MAE = {best_mae:.6f}")

plt.figure(figsize=(12, 5))
plt.plot(price.index, y, color="green", label="Real ln(p)")
plt.plot(price.index, y_hat, color="red", label="LPPL")
plt.axvline(pd.Timestamp("2026-10-06"), color="gray", linestyle="--", label="tc")
plt.title(f"LPPL fit, MAE = {best_mae:.4f}")
plt.legend()
plt.show()