import numpy as np
import matplotlib.pyplot as plt

# One LIF neuron in NumPy:
#   1. 200 steps with constant input: plot membrane potential U and spikes.
#   2. Sweep the input current and plot spike count against current, to
#      confirm the threshold current I = theta * (1 - beta).

T = 200
const_input = 0.81
beta = 0.2
theta = 1.0


def simulate_lif(current, beta=beta, theta=theta, T=T):
    # U(t + 1) = beta * U(t) + current - reset * theta
    mem_pot = []
    spike = []
    u_t = 0
    reset = 0
    for i in range(0, T):
        u_t = beta * u_t + current - reset * theta
        reset = 0 if u_t <= theta else 1
        mem_pot.append(u_t)
        spike.append(reset)
    return mem_pot, spike


# 1. Single run with constant input
t = np.arange(T)
mem_pot, spike = simulate_lif(const_input)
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

# 2. Sweep input current. With beta = 0.2 the threshold current is 0.8,
#    so the sweep runs to 1.0 to show where spiking starts.
currents = np.linspace(0, 1.0, 201)
counts = [simulate_lif(c)[1].count(1) for c in currents]
i_threshold = theta * (1 - beta)

fig2, ax = plt.subplots(figsize=(8, 4))
ax.plot(currents, counts)
ax.axvline(i_threshold, color='k', linestyle='--', label=f"θ(1−β) = {i_threshold:.2f}")
ax.set_xlabel("input current")
ax.set_ylabel(f"spikes in {T} steps")
ax.set_title("Spike count vs input current")
ax.legend(loc='upper left')
plt.tight_layout()

first_spiking = currents[np.argmax(np.array(counts) > 0)]
print(f"Predicted threshold current: {i_threshold:.3f}, first current that spikes: {first_spiking:.3f}")


import os
os.makedirs("results", exist_ok=True)
fig.savefig("results/lif_trace.png", dpi=150, bbox_inches="tight")
fig2.savefig("results/lif_current_sweep.png", dpi=150, bbox_inches="tight")

plt.show()
