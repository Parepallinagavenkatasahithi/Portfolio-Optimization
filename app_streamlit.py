import numpy as np
import pandas as pd
import yfinance as yf

import matplotlib.pyplot as plt
import io, base64, datetime

import streamlit as st

# ✅ Updated Qiskit ≥1.0 imports
from qiskit_algorithms import QAOA
from qiskit_algorithms.optimizers import COBYLA
from qiskit_optimization import QuadraticProgram
from qiskit_optimization.algorithms import MinimumEigenOptimizer

try:
    from qiskit_aer.primitives import Sampler as AerSampler
    HAVE_AER = True
except Exception:
    from qiskit.primitives import Sampler
    HAVE_AER = False

from qiskit_algorithms.utils import algorithm_globals



def fetch_prices(tickers, start, end):
    data = yf.download(tickers, start=start, end=end, auto_adjust=True, progress=False)["Close"]
    if isinstance(data, pd.Series):
        data = data.to_frame()
    return data.dropna(how="all").fillna(method="ffill")


def compute_mu_cov(prices):
    daily = prices.pct_change().dropna()
    mu_daily = daily.mean()
    cov_daily = daily.cov()
    mu = (1 + mu_daily).pow(252) - 1
    cov = cov_daily * 252
    return mu, cov


def build_qubo(mu, cov, lam):
    qp = QuadraticProgram("portfolio_qaoa")
    n = len(mu)
    for i in range(n):
        qp.binary_var(name=f"x_{i}")
    linear = {f"x_{i}": float(mu.iloc[i] - lam * cov.iloc[i, i]) for i in range(n)}
    quadratic = {}
    for i in range(n):
        for j in range(i + 1, n):
            qij = -2.0 * lam * float(cov.iloc[i, j])
            if qij != 0.0:
                quadratic[(f"x_{i}", f"x_{j}")] = qij
    qp.maximize(linear=linear, quadratic=quadratic)
    return qp


def solve_qaoa(qp, reps, seed):
    algorithm_globals.random_seed = seed
    sampler = AerSampler() if HAVE_AER else Sampler()
    optimizer = COBYLA(maxiter=120)
    algo = QAOA(sampler=sampler, optimizer=optimizer, reps=reps)
    solver = MinimumEigenOptimizer(algo)
    return solver.solve(qp)


def evaluate(bits, mu, cov, rf):
    sel = bits.astype(bool)
    if not sel.any():
        return {"assets": [], "ret": 0.0, "risk": 0.0, "sharpe": -np.inf}
    w = np.zeros_like(bits, dtype=float)
    w[sel] = 1.0 / sel.sum()
    ret = float(np.dot(mu.values, w))
    risk = float(np.sqrt(w.T @ cov.values @ w))
    sharpe = (ret - rf) / (risk + 1e-12)
    return {"assets": [mu.index[i] for i, v in enumerate(sel) if v], "ret": ret, "risk": risk, "sharpe": sharpe}


def brute_force(mu, cov, rf):
    n = len(mu)
    best = None
    for mask in range(1, 1 << n):
        bits = np.array([(mask >> i) & 1 for i in range(n)], dtype=int)
        sel = bits.astype(bool)
        w = np.zeros_like(bits, dtype=float)
        w[sel] = 1.0 / sel.sum()
        ret = float(np.dot(mu.values, w))
        risk = float(np.sqrt(w.T @ cov.values @ w))
        sharpe = (ret - rf) / (risk + 1e-12)
        if (best is None) or (sharpe > best["sharpe"]):
            best = {"bits": bits, "ret": ret, "risk": risk, "sharpe": sharpe,
                    "assets": [mu.index[i] for i, v in enumerate(sel) if v]}
    return best


st.set_page_config(page_title="QAOA Portfolio Optimizer", layout="wide")
st.title("⚛️ QAOA Portfolio Optimizer")

with st.sidebar:
    st.header("Settings")
    tickers_default = ["AAPL", "MSFT", "GOOGL", "TSLA", "AMZN", "BTC-USD"]
    tickers = st.text_input("Tickers (comma-separated)", ",".join(tickers_default))
    start = st.date_input("Start date", value=datetime.date(2024, 1, 1))
    end = st.date_input("End date", value=datetime.date.today())
    rf = st.number_input("Risk-free rate", 0.0, 0.2, 0.02, step=0.005, format="%.3f")
    lam = st.slider("Risk penalty (λ)", 0.05, 2.0, 0.5, step=0.05)
    reps = st.slider("QAOA depth (p)", 1, 3, 1, step=1)
    seed = st.number_input("Seed", 0, 9999, 42)

if st.button("Run Optimization"):
    tick_list = [t.strip() for t in tickers.split(",") if t.strip()]
    try:
        prices = fetch_prices(tick_list, str(start), str(end))
        mu, cov = compute_mu_cov(prices)
        qp = build_qubo(mu, cov, lam)
        res = solve_qaoa(qp, reps, int(seed))
        bits = np.array([int(res.variables_dict[f"x_{i}"]) for i in range(len(tick_list))], dtype=int)
        qaoa_eval = evaluate(bits, mu, cov, rf)
        classical = brute_force(mu, cov, rf) if len(tick_list) <= 16 else None

        col1, col2 = st.columns(2)
        with col1:
            st.subheader("QAOA Result")
            st.write({"assets": qaoa_eval["assets"], "return": round(qaoa_eval["ret"], 4),
                      "risk": round(qaoa_eval["risk"], 4), "sharpe": round(qaoa_eval["sharpe"], 4)})
        with col2:
            st.subheader("Classical Baseline" + (" (brute force)" if classical else " (skipped)"))
            if classical:
                st.write({"assets": classical["assets"], "return": round(classical["ret"], 4),
                          "risk": round(classical["risk"], 4), "sharpe": round(classical["sharpe"], 4)})
            else:
                st.info("Too many assets for brute force; add a heuristic if needed.")

        # Charts
        fig, ax = plt.subplots(figsize=(6, 4))
        x = tick_list
        y = [1 if t in qaoa_eval["assets"] else 0 for t in tick_list]
        ax.bar(x, y)
        ax.set_title("Selected Assets (QAOA)")
        ax.set_ylabel("Chosen (0/1)")
        st.pyplot(fig)

        fig2, ax2 = plt.subplots(figsize=(6, 4))
        ax2.scatter([qaoa_eval["risk"]], [qaoa_eval["ret"]])
        ax2.text(qaoa_eval["risk"], qaoa_eval["ret"], " QAOA")
        if classical:
            ax2.scatter([classical["risk"]], [classical["ret"]])
            ax2.text(classical["risk"], classical["ret"], " Classical")
        ax2.set_title("Risk vs Return")
        ax2.set_xlabel("Risk (volatility)")
        ax2.set_ylabel("Expected Return")
        st.pyplot(fig2)

    except Exception as e:
        st.error(f"Error: {e}")
        st.stop()

st.caption("Tip: keep 5–8 assets for fast QAOA demos. Increase λ to be more risk-averse.")
