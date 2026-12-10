
# GridWorld: Tabular Q-Learning

## Overview

This project implements a custom 5x5 GridWorld environment
and trains a reinforcement learning agent using tabular
Q-learning.

The agent learns to navigate from a starting position to
a goal while avoiding obstacles and minimizing unnecessary
movements.

The project covers environment design, Markov Decision
Processes, epsilon-greedy action selection, Q-learning,
model persistence, automated testing and evaluation.

## Environment

| Property | Value |
|---|---|
| Grid size | 5 x 5 |
| Start position | (4, 0) |
| Goal position | (0, 4) |
| Valid states | 22 |
| Obstacles | (1, 1), (2, 1), (3, 3) |
| Actions | Up, Down, Left, Right |
| Maximum episode steps | 50 |

### Reward structure

| Event | Reward |
|---|---:|
| Reaching goal | +10 |
| Normal movement | -1 |
| Obstacle collision | -5 |
| Boundary collision | -2 |

## Algorithm

Tabular Q-learning with an epsilon-greedy action-selection
strategy.

### Hyperparameters

| Parameter | Value |
|---|---:|
| Training episodes | 2,000 |
| Learning rate (alpha) | 0.1 |
| Discount factor (gamma) | 0.9 |
| Initial epsilon | 1.0 |
| Epsilon decay | 0.995 |
| Minimum epsilon | 0.01 |

The Q-table contains 88 state-action values (22 states
multiplied by 4 actions).

## Evaluation

The trained Q-table was saved in JSON format and loaded
into a separate evaluation program.

Evaluation was performed over 100 episodes without
epsilon-based exploration or Q-value updates.

| Metric | Result |
|---|---:|
| Evaluation episodes | 100 |
| Goals reached | 100 |
| Success rate | 100% |
| Average reward | +3.00 |
| Average steps | 8.00 |

The agent achieved the shortest possible route in this
environment, which requires eight movements.

## Automated Testing

The project includes 18 automated tests covering:

- Environment initialization and reset
- State space and transitions
- Reward calculations
- Episode termination
- Q-table initialization
- Epsilon-greedy action selection
- Q-learning updates
- Q-table saving and loading

Run the tests from this directory:

```bash
PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 python -m pytest -q tests/
```

## Running the project

Train the agent and save its Q-table:

```bash
python train_q_learning.py
```

Evaluate the previously saved Q-table:

```bash
python evaluate_saved_agent.py
```

## Limitations

- The environment uses deterministic transitions.
- The agent uses a tabular representation.
- Training and evaluation use one fixed grid configuration.
- Generalization to different environments has not been tested.

## Technologies

- Python
- NumPy / Matplotlib
- Pytest
- JSON
- Tabular Q-learning
