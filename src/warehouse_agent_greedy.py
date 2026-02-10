import random
from collections import deque
from warehouse_env import WarehouseEnv


class GreedyManhattanAgent:
    """
    A greedy agent that navigates using Manhattan distance.
    - Computes Manhattan distance to current goal (pickup if no item, dropoff if carrying)
    - Chooses action (N/S/E/W) that reduces distance
    - Falls back to random valid moves if stuck
    - Tracks last N positions to detect loops; triggers random escape if loop detected
    """

    def __init__(self, loop_history_size: int = 20, escape_steps: int = 4):
        """
        Args:
            loop_history_size: Number of recent positions to track for loop detection
            escape_steps: Number of random moves to take when loop is detected
        """
        self.loop_history_size = loop_history_size
        self.escape_steps = escape_steps
        self.position_history = deque(maxlen=loop_history_size)
        self.escape_counter = 0
        self.env = None  # Will store environment reference for wall checking

    def reset(self):
        """Reset agent state for a new episode."""
        self.position_history.clear()
        self.escape_counter = 0

    def manhattan_distance(self, pos1: tuple[int, int], pos2: tuple[int, int]) -> int:
        """Compute Manhattan distance between two positions."""
        return abs(pos1[0] - pos2[0]) + abs(pos1[1] - pos2[1])

    def is_loop_detected(self, current_pos: tuple[int, int]) -> bool:
        """Check if current position appears frequently in recent history (loop detection)."""
        # Count occurrences of current_pos in history
        count = sum(1 for pos in self.position_history if pos == current_pos)
        # Trigger loop detection if position appears 2+ times (more sensitive)
        return count >= 2

    def is_valid_move(self, pos: tuple[int, int], env: WarehouseEnv) -> bool:
        """Check if a position is valid (not a wall)."""
        r, c = pos
        if r < 0 or c < 0 or r >= env.height or c >= env.width:
            return False
        return env.grid[r][c] != "#"

    def get_action(self, obs: dict, env: WarehouseEnv = None) -> str:
        """
        Select action based on greedy Manhattan distance to goal.

        Args:
            obs: Observation dictionary from env (must contain robot_pos, has_item,
                 pickup_pos, dropoff_pos)
            env: Environment reference for wall checking

        Returns:
            Action string: one of ["N", "E", "S", "W", "PICK", "DROP", "WAIT"]
        """
        robot_pos = obs["robot_pos"]
        has_item = obs["has_item"]
        pickup_pos = obs["pickup_pos"]
        dropoff_pos = obs["dropoff_pos"]

        # Store environment reference
        if env is not None:
            self.env = env

        # Determine goal based on item status
        if has_item:
            goal = dropoff_pos
            # If at dropoff, attempt drop
            if robot_pos == goal:
                return "DROP"
        else:
            goal = pickup_pos
            # If at pickup, attempt pick
            if robot_pos == goal:
                return "PICK"

        # If goal not found, wait
        if goal is None:
            return "WAIT"

        # Helper function to get all valid moves
        def get_valid_moves():
            valid_moves = []
            for action in ["N", "E", "S", "W"]:
                deltas = {"N": (-1, 0), "E": (0, 1), "S": (1, 0), "W": (0, -1)}
                dr, dc = deltas[action]
                next_pos = (robot_pos[0] + dr, robot_pos[1] + dc)
                if self.env and self.is_valid_move(next_pos, self.env):
                    valid_moves.append((action, next_pos))
            return valid_moves

        # Update position history AFTER checking for pick/drop actions
        self.position_history.append(robot_pos)

        # Handle escape mode: take random valid moves to break loops
        if self.escape_counter > 0:
            self.escape_counter -= 1
            valid_moves = get_valid_moves()
            if valid_moves:
                return random.choice([action for action, _ in valid_moves])
            return "WAIT"

        # Detect loop and enter escape mode
        if self.is_loop_detected(robot_pos):
            self.escape_counter = self.escape_steps
            valid_moves = get_valid_moves()
            if valid_moves:
                return random.choice([action for action, _ in valid_moves])
            return "WAIT"

        # Greedy Manhattan distance: try all moves, pick best valid one
        current_dist = self.manhattan_distance(robot_pos, goal)
        best_action = None
        best_dist = current_dist

        valid_moves = get_valid_moves()

        for action, next_pos in valid_moves:
            # Compute distance from next position to goal
            next_dist = self.manhattan_distance(next_pos, goal)

            # Choose action that reduces distance (greedy)
            if next_dist < best_dist:
                best_dist = next_dist
                best_action = action

        # If found an improving move, take it
        if best_action is not None:
            return best_action

        # Fallback: if no move improves distance, take random valid move
        # This prevents getting stuck waiting
        if valid_moves:
            return random.choice([action for action, _ in valid_moves])

        # Only wait if truly no valid moves exist
        return "WAIT"


def main():
    """Example: run the greedy agent and visualize."""
    from warehouse_viz import replay_animation

    env = WarehouseEnv()
    agent = GreedyManhattanAgent(loop_history_size=15, escape_steps=8)

    obs = env.reset()
    agent.reset()

    frames = []
    metrics = {"rewards": [], "battery": [], "dist_pickup": [], "dist_dropoff": []}

    total_reward = 0
    step = 0

    while True:
        # Render current frame
        frames.append(env.render_grid())

        # Get agent action (pass env for wall checking)
        action = agent.get_action(obs, env)

        # Step environment
        obs, reward, terminated, truncated, info = env.step(action)
        total_reward += reward

        # Track metrics
        metrics["rewards"].append(reward)
        metrics["battery"].append(obs["battery"])

        pickup_pos = obs["pickup_pos"]
        dropoff_pos = obs["dropoff_pos"]
        if pickup_pos:
            metrics["dist_pickup"].append(
                agent.manhattan_distance(obs["robot_pos"], pickup_pos)
            )
        if dropoff_pos:
            metrics["dist_dropoff"].append(
                agent.manhattan_distance(obs["robot_pos"], dropoff_pos)
            )

        step += 1
        print(
            f"Step {step}: Action={action}, Reward={reward:.2f}, "
            f"Total={total_reward:.2f}, Battery={obs['battery']}, "
            f"Has Item={obs['has_item']}"
        )

        if terminated or truncated:
            break

    print(f"\nEpisode finished: Total Reward={total_reward:.2f}, Steps={step}")
    print("Displaying animation...")
    replay_animation(frames, metrics, interval_ms=150, speed=1.0)


if __name__ == "__main__":
    main()
