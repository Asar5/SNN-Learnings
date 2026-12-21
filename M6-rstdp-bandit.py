
# R-STDP on a two-armed bandit: two LIF neurons, eligibility traces, 5-trial reward delay.
import numpy as np
from collections import deque

p = [0.2, 0.8]
w = [0.5, 0.5]
e = np.zeros(2)
trials = 1000
learning_rate = 0.05
lam = 0.8
delay = 5
sigma = 0.6
pending = deque()
baseline = 0
chosen_bandit_list = []

def leaky_if(beta=0.8, theta=1.0, T=10):
    mem = np.zeros(2)
    reset = np.zeros(2)
    counts = np.zeros(2)
    for t in range(0, T):
        mem = beta*mem + (w + sigma*np.random.randn(len(w))) - reset * theta
        reset = (mem > theta).astype(float)
        counts += reset
    return counts

for trial in range(trials):
    # act in the env
    # current = w + sigma*np.random.randn(len(w))
    # chosen_bandit = np.argmax(current)

    # act in the env, increase time step and check spikes in leaky neuron
    spikes = leaky_if()
    chosen_bandit = np.random.randint(2) if spikes[0] == spikes[1] else int(np.argmax(spikes))

    # eligibility traces all decrease after a step in the env:
    e *= lam
    # the chosen bandit's trace increases
    e[chosen_bandit] += 1

    # reward from chosen action
    reward = 1 if np.random.rand() < p[chosen_bandit] else 0
    # reward is added to buffer (since reward is delayed by 5 timesteps)
    pending.append(reward)

    if len(pending) > delay:
        delayed_reward = pending.popleft()
        w += (delayed_reward - baseline) * learning_rate * e
        w = np.clip(w, 0, 5)
        baseline += 0.05 * (delayed_reward - baseline)
    chosen_bandit_list.append(chosen_bandit)

print("Weights: {}".format(w))
print("Average selection: {}".format(np.mean(chosen_bandit_list[-300:])))
