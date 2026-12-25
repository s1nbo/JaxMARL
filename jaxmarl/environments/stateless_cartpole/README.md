# Stateless CartPole

A single-agent memory task from [POPGym](https://arxiv.org/abs/2303.01859), included to validate recurrent architectures. It is CartPole without the two velocities in the observation, so the agent must infer them from past positions.

| Task | Difficulty | `max_steps` | `noise_sigma` |
|---|---|---|---|
| Stateless CartPole | Easy / Medium / Hard | 200 / 400 / 600 | 0 |
| Noisy Stateless CartPole | Easy / Medium / Hard | 200 | 0.1 / 0.2 / 0.3 |

```python
env = jaxmarl.make("stateless_cartpole", max_steps=600)
```

* **Observation**: cart position, pole angle, previous action (one-hot) and a first-step flag, 5 values in total. Gaussian noise with standard deviation `noise_sigma` is added to the position and the angle.
* **Actions**: push left or right.
* **Reward**: `1 / max_steps` per step, so a perfect episode returns 1.
