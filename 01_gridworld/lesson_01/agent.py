import random
import json


class RandomAgent:

    def __init__(self, actions):
        self.actions = actions

    def select_action(self, state):
        return random.choice(self.actions)
    

class PolicyAgent:

    def __init__(self, goal_position):
        self.goal_position = goal_position

    def select_action(self, state):

        row, col = state
        goal_row, goal_col = self.goal_position

        # Move vertically towards the goal
        if row > goal_row:
            return "up"

        elif row < goal_row:
            return "down"

        # Move horizontally towards the goal
        elif col < goal_col:
            return "right"

        elif col > goal_col:
            return "left"

class QLearningAgent:
    def __init__(self, states, actions, epsilon=0.1, alpha=0.1, gamma=0.9):
        self.actions = actions
        self.epsilon = epsilon
        self.alpha = alpha
        self.gamma = gamma

        # Initialize the table
        self.q_table = {}

        for state in states:
            self.q_table[state] = {}

            for action in actions:
                self.q_table[state][action] = 0.0

    def select_action(self, state):

        # Exploration
        if random.random() < self.epsilon:
            return random.choice(self.actions)

        # Exploitation
        q_values = self.q_table[state]

        max_value = max(q_values.values())

        # Find actions with the highest Q-value
        best_actions = [
            action
            for action, value in q_values.items()
            if value == max_value
        ]

        # Randomly select among tied best actions
        return random.choice(best_actions)

    def update(self, state, action, reward, next_state, done):

        # Get the current Q_value
        current_q = self.q_table[state][action]

        # Calculate the learning target
        if done:
            target = reward

        else:
            max_future_q = max(
                self.q_table[next_state].values()
            )

            target = reward + self.gamma * max_future_q

        # Calculate the new Q_value
        new_q = current_q + self.alpha * (
            target - current_q
        ) 

        # Update the Q_table
        self.q_table[state][action] = new_q

        return new_q

    
    def save_q_table(self, filepath):

        # Convert tuple state keys into strings
        serializable_table = {
            f"{state[0]},{state[1]}": action_values
            for state, action_values in self.q_table.items()
        }

        # Save the Q-table as JSON
        with open(filepath, "w", encoding="utf-8") as file:
            json.dump(serializable_table, file, indent=4)


    def load_q_table(self, filepath):

        # Load the saved JSON file
        with open(filepath, "r", encoding="utf-8") as file:
            saved_table = json.load(file)

        # Convert string state keys back into tuples
        self.q_table = {
            tuple(map(int, state.split(","))): {
                action: float(value)
                for action, value in action_values.items()
            }
            for state, action_values in saved_table.items()
        }

