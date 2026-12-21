import numpy as np
import matplotlib.pyplot as plt

# In NumPy, simulate one LIF neuron for 200 steps with constant input.
# Plot U and the spikes. Then sweep input current from 0 to 0.6 and plot
# spike count against current. Confirm the threshold current I = θ(1−β).
# It takes about 20 lines and is worth doing before you touch any library.

T = 200
const_input = 0.81
beta = 0.2
theta = 1.0
mem_pot = []
spike = []
t = np.arange(T)
# U(t + 1) = beta * U(t) + const_input - reset * theta
u_t = 0
reset = 0
for i in range(0, T):
    u_t = beta * u_t + const_input - re

    set * theta
    reset = 0 if u_t <= theta else 1
    mem_pot.append(u_t)
    spike.append(reset)
num_spikes = spike.count(1)

fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(10, 5), sharex=True, gridspec_kw={'height_ratios': [3, 1]})

ax1.plot(t, mem_pot, label="membrane potential")
ax1.axhline(theta, color='k', linestyle='--', label="membrane threshold")
ax1.set_ylabel("U")
ax1.legend(loc='upper right')

ax2.vlines(t, 0, spike, color="orange")
ax2.set_ylim(0, 1.1)
ax2.set_yticks([])
ax2.set_ylabel("spikes")
ax2.set_xlabel("time_step")

fig.suptitle(f"LIF neuron: {num_spikes} spikes in {T} steps")
plt.tight_layout()
plt.show()