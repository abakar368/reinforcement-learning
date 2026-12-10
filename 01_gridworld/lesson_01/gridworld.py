import matplotlib.pyplot as plt

class GridWorld:
    def __init__(self, size=5):
        self.size = size
        self.max_steps = 50
        self.step_count = 0
        self.goal_reward = 10
        self.step_penalty = -1
        self.obstacle_penalty = -5
        self.boundary_penalty = -2
        
        # Starting positon: Bottom right
        self.start_position = (4, 0)

        # Goal position: Top-left
        self.goal_position = (0, 4)

        # Obstacles
        self.obstacles = {
            (1, 1),
            (2, 1),
            (3, 3)
        }

        # Current agent position
        self.agent_position = self.start_position

        # All valid states (excluding obstacles)
        self.states = {
            (row, col)
            for row in range(self.size)
            for col in range(self.size)
            if (row, col) not in self.obstacles
        }

        # Available actions
        self.actions = ["up", "down", "left", "right"]

        # Discount factor
        self.gamma = 0.9

    
    def step(self, action):

        # Save the current state
        current_state = self.agent_position

        # Calculate the next state
        next_state = self.get_next_state(current_state, action)

        # Calculate the reward
        reward = self.get_reward(
            current_state,
            action,
            next_state
        )

        # Update the agent position
        self.agent_position = next_state

        # Increase the step counter
        self.step_count += 1

        # Check whether the episode has ended
        done = (
            self.agent_position == self.goal_position
            or self.step_count >= self.max_steps
        )

        return self.agent_position, reward, done

    def reset(self):
        self.agent_position = self.start_position
        self.step_count = 0

        return self.agent_position

    def render(self, ax=None):
        if ax is None:
            fig, ax = plt.subplots(figsize=(6,6))
        else:
            ax.clear()

        # Draw grid
        ax.set_xlim(0, self.size)
        ax.set_ylim(0, self.size)
        ax.set_xticks(range(0, self.size + 1))
        ax.set_yticks(range(0, self.size + 1))
        ax.grid(True)

        # Display obstacle
        for row, col in self.obstacles:
            ax.add_patch(
                plt.Rectangle(
                    (col, self.size - row - 1),
                    1, 1,
                    color="gray"
                )
            )

        # Display goal
        goal_row, goal_col = self.goal_position
        ax.add_patch(
            plt.Rectangle(
                (goal_col, self.size - goal_row - 1),
                1,1,
                color="green"
            )
        )

        # Display agent
        agent_row, agent_col = self.agent_position
        ax.add_patch(
            plt.Circle(
                (agent_col + 0.5, self.size - agent_row - 0.5),
                0.3,
                color="blue"
            )
        )

        ax.set_title("GridWorld Environment")
        ax.set_aspect("equal")

        return ax

    def get_next_state(self, state, action):

        movements = {
            "up" : (-1,0),
            "down" : (1,0),
            "left" : (0,-1),
            "right" : (0,1)
        }

        if action not in movements:
            raise ValueError("Invalid action")

        row, col = state
        d_row, d_col = movements[action]

        new_position = (row + d_row, col + d_col)

        # Check boundaries obstacle
        if not (0 <= new_position[0] < self.size and
                0 <= new_position[1] < self.size):
            return state

        if new_position in self.obstacles:
            return state

        return new_position

    def get_reward(self, state, action, next_state):

        # Reaching goal
        if next_state == self.goal_position:
            return self.goal_reward

        # Hitting a boundary
        if next_state == state:
            row, col = state

            movements = {
                "up": (-1, 0),
                "down": (1, 0),
                "left": (0, -1),
                "right": (0, 1)
            }

            d_row, d_col = movements[action]
            attempted_position = (row + d_row, col + d_col)

            if not (0 <= attempted_position[0] < self.size and
                    0 <= attempted_position[1] < self.size):
                return self.boundary_penalty

            # Otherwise, the agent hit an obstacle
            return self.obstacle_penalty

        # Normal movement
        return self.step_penalty