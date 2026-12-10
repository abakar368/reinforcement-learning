
from gridworld import GridWorld
import matplotlib.pyplot as plt

env = GridWorld()

actions = [
    "up",
    "up",
    "right",
    "right",
    "up",
    "right"
]

plt.ion()

fig, ax = plt.subplots(figsize=(6, 6))

env.render(ax)
plt.pause(1.5)

for action in actions:
    state, reward, done = env.step(action)

    print(
        f"Action: {action}, "
        f"Position: {state}, "
        f"Reward: {reward}"
    )

    env.render(ax)
    plt.pause(0.8)

    if done:
        print("Episode finished!")
        break

plt.ioff()
plt.show()
