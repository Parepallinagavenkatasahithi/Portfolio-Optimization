import numpy as np
import pandas as pd
import yfinance as yf

from qiskit_optimization import QuadraticProgram
from qiskit_optimization.algorithms import MinimumEigenOptimizer

# ✅ Correct Qiskit ≥1.0 imports
from qiskit_algorithms.minimum_eigensolvers import QAOA
from qiskit_algorithms.optimizers import COBYLA
from qiskit.primitives import Sampler


# ---------------------------
# Step 1: Download Data
# ---------------------------
assets = ["AAPL", "MSFT", "GOOGL", "TSLA", "AMZN", "BTC-USD"]

print("\n📥 Downloading market data...")
data = yf.download(assets, start="2024-01-01", end="2024-12-31", auto_adjust=True)["Close"]

# daily returns (⚡ patched: no FutureWarning)
returns = data.pct_change(fill_method=None).dropna()
mu = returns.mean().values
cov = returns.cov().values
n = len(assets)

print("\n📊 Assets:", assets)
print("📈 Expected daily returns:", np.round(mu, 6))
print("📉 Covariance matrix shape:", cov.shape)


# ---------------------------
# Step 2: Build Quadratic Program
# ---------------------------
qp = QuadraticProgram()
for i in range(n):
    qp.binary_var(name=f"x{i}")

linear = -mu
quadratic = 0.5 * cov
qp.minimize(linear=linear, quadratic=quadratic)


# ---------------------------
# Step 3: Solve with QAOA
# ---------------------------
print("\n⚛️ Running QAOA optimization...")
sampler = Sampler()
qaoa = QAOA(sampler=sampler, optimizer=COBYLA(), reps=1)

qaoa_solver = MinimumEigenOptimizer(qaoa)
qaoa_result = qaoa_solver.solve(qp)
selected_qaoa = [assets[i] for i, bit in enumerate(qaoa_result.x) if bit > 0.5]


# ---------------------------
# Step 4: Classical Baseline
# ---------------------------
print("🧮 Running classical brute force baseline...")
best_value = float("inf")
best_subset = None

for mask in range(1, 2**n):
    x = np.array([int(b) for b in format(mask, f"0{n}b")])
    val = x @ quadratic @ x + linear @ x
    if val < best_value:
        best_value = val
        best_subset = x

selected_classical = [assets[i] for i, bit in enumerate(best_subset) if bit > 0.5]


# ---------------------------
# Step 5: Results
# ---------------------------
print("\n================= RESULTS =================")
print("⚛️ QAOA Solution")
print("   Selected assets:", selected_qaoa)
print("   Objective value:", round(qaoa_result.fval, 6))

print("\n🧮 Classical Baseline")
print("   Selected assets:", selected_classical)
print("   Objective value:", round(best_value, 6))
print("==========================================\n")
