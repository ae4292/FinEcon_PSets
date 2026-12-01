#%%
import numpy as np
import matplotlib.pyplot as plt

alpha = 0.33
beta = 0.99
sig = 0.01

#%%
log_A_vec = sig * np.random.normal(0,1,100000)
A_vec = np.exp(log_A_vec)
K_vec = np.zeros(len(A_vec))
initial_K = 1
for i in range(1, len(A_vec)):
    K_vec[i] = alpha * beta * K_vec[i-1]**(alpha-1) * A_vec[i-1] ** (1-alpha)

C_vec = K_vec ** alpha * A_vec ** (1-alpha) - K_vec[:-1]
risk_free = beta * C_vec[1:] / C_vec[:-1]
risk_free = 1/beta * C_vec[1:] / C_vec[:-1]