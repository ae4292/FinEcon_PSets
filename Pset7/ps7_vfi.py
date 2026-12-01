"""
E163 Problem Set 7, Problem 2(c): value function iteration.

Model
    max E_0 sum_t beta^t D_t,   D_t = A_t K_t^alpha - I_t,   K_{t+1} = (1 - delta) K_t + I_t
    log A_{t+1} = (1 - rho) log A + rho log A_t + sigma eps_{t+1}

Run:  python ps7_vfi.py
"""

import numpy as np
from scipy.stats import norm

# Calibration
ALPHA, DELTA, BETA, SIGMA, RHO, A_MEAN = 0.33, 0.02, 0.99, 0.01, 0.95, 1.0
R = 1 / BETA - 1                      # r = 1/beta - 1

# Numerical settings
N_A, N_K = 15, 1001                   # productivity states, capital grid points
TOL = 1e-6                            # VFI stops when max |V_new - V| < TOL
T_SIM, T_BURN = 100_000, 1_000        # periods kept, periods dropped
SEED = 0                              # fixed seed: results are reproducible


def steady_state():
    """Deterministic steady state, A_t = A (part b)."""
    K = (ALPHA * A_MEAN / (R + DELTA)) ** (1 / (1 - ALPHA))
    I = DELTA * K
    D = A_MEAN * K**ALPHA - I
    V = D / (1 - BETA)
    return K, I, D, V


def tauchen(n, rho, sigma, mean, width=3.0):
    """Markov chain for log A: grid of n points and transition matrix T[i, l]."""
    sd = sigma / np.sqrt(1 - rho**2)                      # unconditional sd
    grid = np.linspace(mean - width * sd, mean + width * sd, n)
    step = grid[1] - grid[0]

    T = np.empty((n, n))
    for i in range(n):
        mu = (1 - rho) * mean + rho * grid[i]             # E[log A_{t+1} | i]
        upper = norm.cdf((grid + step / 2 - mu) / sigma)
        lower = norm.cdf((grid - step / 2 - mu) / sigma)
        T[i] = upper - lower                              # prob. of each interval
        T[i, 0], T[i, -1] = upper[0], 1 - lower[-1]       # end points take the tails
    return grid, T


def solve_vfi(A, T, K, V0):
    """Iterate V = BV on the grid. V[i, k] = V(K_k, A_i); policy[i, k] = index of K'."""
    cash = A[:, None] * K**ALPHA + (1 - DELTA) * K        # A_i K_k^alpha + (1-delta) K_k
    V = np.full((len(A), len(K)), V0)
    changes = []
    while True:
        EV = T @ V                                        # EV[i, k'] = E[V(K', A') | A_i]
        V_new, policy = np.empty_like(V), np.empty(V.shape, dtype=int)
        for i in range(len(A)):
            # objective[k, k'] = dividend + beta * E[V(K', A')]
            objective = cash[i][:, None] - K[None, :] + BETA * EV[i][None, :]
            policy[i] = objective.argmax(axis=1)
            V_new[i] = objective.max(axis=1)
        changes.append(np.abs(V_new - V).max())
        V = V_new
        if changes[-1] < TOL:
            return V, policy, np.array(changes)


def simulate(T, policy, K, K_start):
    """Simulate state indices: A_{t+1} drawn from row i_t of T, K_{t+1} from the policy."""
    rng = np.random.default_rng(SEED)
    n = T_SIM + T_BURN
    u = rng.random(n + 1)
    T_cum = T.cumsum(axis=1)
    i = np.empty(n + 1, dtype=int)
    k = np.empty(n + 1, dtype=int)
    i[0], k[0] = len(T) // 2, np.abs(K - K_start).argmin()   # middle state, K near K_bar
    for t in range(n):
        i[t + 1] = min(np.searchsorted(T_cum[i[t]], u[t + 1]), len(T) - 1)
        k[t + 1] = policy[i[t], k[t]]
    return i[T_BURN:], k[T_BURN:]                          # drop the burn-in


def series(i, k, A, K, V):
    """Simulated A_t, K_t, I_t, D_t, prices and returns."""
    A_t, K_t, K_next = A[i[:-1]], K[k[:-1]], K[k[1:]]
    I_t = K_next - (1 - DELTA) * K_t
    D_t = A_t * K_t**ALPHA - I_t
    V_t = V[i, k]                                          # cum-dividend value
    P_t = V_t[:-1] - D_t                                   # ex-dividend price
    return dict(A=A_t, K=K_t, I=I_t, D=D_t,
                R_stock=V_t[1:] / P_t - 1,                 # (D_{t+1} + P_{t+1}) / P_t - 1
                R_invest=ALPHA * A[i[1:]] * K_next**(ALPHA - 1) - DELTA)


def solve_model():
    K_bar, I_bar, D_bar, V_bar = steady_state()
    log_A, T = tauchen(N_A, RHO, SIGMA, np.log(A_MEAN))
    A = np.exp(log_A)
    K = np.linspace(0.1 * K_bar, 1.9 * K_bar, N_K)
    V, policy, changes = solve_vfi(A, T, K, V_bar)
    i, k = simulate(T, policy, K, K_bar)
    return dict(K_bar=K_bar, I_bar=I_bar, D_bar=D_bar, V_bar=V_bar, A=A, T=T, K=K,
                V=V, policy=policy, changes=changes, sim=series(i, k, A, K, V))


def report(m):
    sim, K, policy = m["sim"], m["K"], m["policy"]

    print("Steady state (part b)")
    print(f"  K = {m['K_bar']:.3f}   I = {m['I_bar']:.3f}   D = {m['D_bar']:.3f}   V = {m['V_bar']:.2f}")

    print("\nValue function iteration")
    print(f"  {len(m['changes'])} iterations, last change {m['changes'][-1]:.1e}")
    K_euler = (ALPHA * (m["T"] @ m["A"]) / (R + DELTA)) ** (1 / (1 - ALPHA))  # closed-form policy
    gap = np.abs(K[policy[:, 0]] - K_euler).max() / (K[1] - K[0])
    print(f"  policy flat in K_t:                 {bool((policy == policy[:, :1]).all())}")
    print(f"  largest gap to Euler solution:      {gap:.2f} grid steps")
    print(f"  K_t+1 chosen within [{K[policy.min()] / m['K_bar']:.2f}, "
          f"{K[policy.max()] / m['K_bar']:.2f}] x K_bar (grid: [0.10, 1.90])")

    print(f"\nSimulation ({T_SIM:,} periods, seed {SEED})")
    print(f"  corr(I_t, A_t) = {np.corrcoef(sim['I'], sim['A'])[0, 1]:.3f}")
    print(f"  corr(D_t, A_t) = {np.corrcoef(sim['D'], sim['A'])[0, 1]:.3f}")

    excess = sim["R_stock"] - R
    print("\nReturns (per period)")
    print(f"  risk-free rate r            {100 * R:.4f}%")
    print(f"  mean stock return           {100 * sim['R_stock'].mean():.4f}%   (sd {100 * sim['R_stock'].std():.3f}%)")
    print(f"  mean investment return      {100 * sim['R_invest'].mean():.4f}%   (sd {100 * sim['R_invest'].std():.3f}%)")
    print(f"  mean excess stock return    {100 * excess.mean():.4f}%   (s.e. {100 * excess.std() / np.sqrt(T_SIM):.4f}%)")


if __name__ == "__main__":
    report(solve_model())
