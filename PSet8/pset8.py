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
I_vec = K_vec[1:]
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
lower = 0.9*K_bar
upper = 1.1*K_bar
Kvec_num= np.linspace(lower, upper, 1000)

k_curr = Kvec_num[:,None,None]     # axis 0: today's K
A_curr = A_grid[None,:,None]   # axis 1: today's A
k_next = Kvec_num[None,None,:]     # axis 2: tomorrow's K'

consumption = A_curr**(1-alpha) * k_curr**alpha - k_next   # (1000, 7, 1000)
V = np.zeros((len(Kvec_num ), len(A_grid)))
diff = 1.0
utility = np.where(consumption > 0, np.log(consumption), -1e10)  # (1000, 7, 1000)
while diff > 1e-6:
    EV = V @ P_mat.T                                  # (K', A): E[V(K',A')|A]
    objective = utility + beta * EV.T[None, :, :]    # (K, A, K')
    V_new = np.max(objective, axis=2)
    diff = np.max(np.abs(V - V_new))
    V = V_new

EV = V @ P_mat.T
objective = utility + beta * EV.T[None, :, :]
optimal_policy_idx = np.argmax(objective, axis=2)     # (K, A) index of best K'
k_optimal = Kvec_num[optimal_policy_idx]                  # (K, A) value of best K'
# %%
A_idx  = mc.simulate_indices(ts_length=100000, init=3) 
K_idx = np.empty(len(A_idx)+1, dtype=int)
first_K = np.argmin(np.abs(Kvec_num - K_bar))
K_idx[0] = first_K
for t in range(len(A_idx)):
    K_idx[t+1] = optimal_policy_idx[K_idx[t], A_idx[t]]
optimal_K = Kvec_num[K_idx]
a_vec = A_grid[A_idx]
C_vec_num = optimal_K[:-1] ** alpha * a_vec ** (1-alpha) - optimal_K[1:]
investment = optimal_K[1:]
Y_vec = optimal_K[:-1] ** alpha * a_vec ** (1-alpha)
div = Y_vec - investment
returns = alpha * Y_vec / optimal_K[:-1]

C_grid = A_grid[None, :]**(1-alpha) * Kvec_num[:, None]**alpha - k_optimal   # C(K, A)
EinvC = (1 / C_grid) @ P_mat.T                                           # E[1/C(K',A') | A], shape (K', A)
risk_free = 1 / (beta * C_vec_num * EinvC[K_idx[1:], A_idx])
# %%
series = dict(C=C_vec_num, Y=Y_vec, I=investment, Rf=risk_free, Re=returns)
for k, v in series.items():
    print(f'{k}: std={np.std(v):.4f}, auto-corr={acf(v, nlags=1)[1]:.4f}')
# %%
plt.plot(C_vec_num[:100], label='Numerical Consumption')  
plt.plot(C_vec[:100], label='Analytical Consumption')
plt.legend()

#%%
plt.plot(optimal_K[:100], label='Numerical Capital')
plt.plot(K_vec[:100], label='Analytical Capital')
plt.legend()
# %%
