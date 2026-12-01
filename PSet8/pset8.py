#%%
import numpy as np
import matplotlib.pyplot as plt

alpha = 0.33
beta = 0.99
sig = 0.01

#%%
np.random.seed(0)
log_A_vec = sig * np.random.normal(0,1,100000)
A_vec = np.exp(log_A_vec)

K_vec = np.zeros(len(A_vec)+1)
initial_K = (alpha * beta) ** (1 / (1 - alpha))
K_vec[0] = initial_K
for i in range(len(A_vec)):
    K_vec[i+1] = alpha * beta * K_vec[i]**alpha * A_vec[i] ** (1-alpha)

C_vec = K_vec[:-1] ** alpha * A_vec ** (1-alpha) - K_vec[1:]
Y_vec = K_vec[:-1] ** alpha * A_vec ** (1-alpha)
risk_free = (1/beta) * K_vec[1:]**alpha / Y_vec * np.exp(-0.5*(1-alpha)**2*sig**2)
equity_ret = alpha * A_vec ** (1-alpha) * K_vec[:-1] ** (alpha-1)

#%%
series = dict(C=C_vec, Y=Y_vec, I=I_vec, Rf=risk_free, Re=equity_ret)
from statsmodels.tsa.stattools import acf
for k, v in series.items():
    print(f'{k}: std={np.std(v):.4f}, auto-corr={acf(v, nlags=1)[1]:.4f}')
# %%
from quantecon.markov.approximation import tauchen
mc = tauchen(7, rho=0, sigma=sig, mu=0, n_std=3)
logA_grid = mc.state_values   
A_grid = np.exp(logA_grid)       
P_mat = mc.P 

#%%
K_bar = (alpha * beta) ** (1 / (1 - alpha))
lower = 0.1*K_bar
upper = 1.9*K_bar
Kvec= np.linspace(lower, upper, 1000)

k_curr = Kvec[:,None,None]     # axis 0: today's K
A_curr = A_grid[None,:,None]   # axis 1: today's A
k_next = Kvec[None,None,:]     # axis 2: tomorrow's K'

dividend = A_curr*k_curr**alpha - k_next   # (1000, 7, 1000)
V = np.zeros((len(Kvec), len(A_grid)))
diff = 1.0

while diff > 1e-6:
    EV = V @ P_mat.T                                  # (K', A): E[V(K',A')|A]
    objective = dividend + beta * EV.T[None, :, :]    # (K, A, K')
    V_new = np.max(objective, axis=2)
    diff = np.max(np.abs(V - V_new))
    V = V_new

EV = V @ P_mat.T
objective = dividend + beta * EV.T[None, :, :]
optimal_policy_idx = np.argmax(objective, axis=2)     # (K, A) index of best K'
k_optimal = Kvec[optimal_policy_idx]                  # (K, A) value of best K'
# %%
A_idx  = mc.simulate_indices(ts_length=100000, init=3) 
K_idx = np.empty(len(A_idx), dtype=int)
first_K = np.argmin(np.abs(Kvec - K_bar))
K_idx[0] = first_K
for t in range(1, len(A_idx)):
    K_idx[t] = optimal_policy_idx[K_idx[t-1], A_idx[t-1]]
optimal_K = Kvec[K_idx]
C_vec = np.empty(len(A_idx)+1)
C_vec = optimal_K[:-1] ** alpha * A_vec ** (1-alpha) - optimal_K[1:]
a_vec = A_grid[A_idx[:-1]]
investment = optimal_K[1:]
Y_vec = optimal_K[:-1] ** alpha * a_vec ** (1-alpha)
div = a_vec * optimal_K[:-1]**alpha - investment
risk_free = (1/beta) * optimal_K[1:]**alpha / Y_vec * np.exp(-0.5*(1-alpha)**2*sig**2)
returns = V[K_idx[1:], A_idx[1:]] / (V[K_idx[:-1], A_idx[:-1]] - div)
# %%
series = dict(C=C_vec, Y=Y_vec, I=investment, Rf=risk_free, Re=returns)
for k, v in series.items():
    print(f'{k}: std={np.std(v):.4f}, auto-corr={acf(v, nlags=1)[1]:.4f}')
# %%
    