import math
import random
from warehouse_env import WarehouseEnv


class ReflexAgent:
    """
    A simple reflex agent that uses condition-action rules.

    Decision logic:
    1. If at goal (pickup/dropoff), execute action (PICK/DROP)
    2. Compute direction to goal (8 directions: N, NE, E, SE, S, SW, W, NW)
    3. Apply rule-based movement toward goal
    4. Fallback to closest valid direction if target blocked
    """

    def __init__(self):
        self.env = None

    def reset(self):
        """Reset agent state for new episode."""
        pass

    def compute_direction(self, pos1: tuple[int, int], pos2: tuple[int, int]) -> str:
        """
        Compute one of 8 directions from pos1 to pos2.
        Returns: "N", "NE", "E", "SE", "S", "SW", "W", "NW"
        """
        dy = pos2[0] - pos1[0]  # positive = south
        dx = pos2[1] - pos1[1]  # positive = east

        # Determine primary direction
        if dy < 0 and dx == 0:
            return "N"
        elif dy < 0 and dx > 0:
            return "NE"
        elif dy == 0 and dx > 0:
            return "E"
        elif dy > 0 and dx > 0:
            return "SE"
        elif dy > 0 and dx == 0:
            return "S"
        elif dy > 0 and dx < 0:
            return "SW"
        elif dy == 0 and dx < 0:
            return "W"
        elif dy < 0 and dx < 0:
            return "NW"
        else:
            return "N"  # at same position

    def direction_to_action(self, direction: str) -> str:
        """
        Convert 8-point direction to 4-point action.
        For diagonal directions, prefer horizontal movement.
        """
        direction_map = {
            "N": "N",
            "NE": "E",  # prefer E
            "E": "E",
            "SE": "E",  # prefer E
            "S": "S",
            "SW": "W",  # prefer W
            "W": "W",
            "NW": "W",  # prefer W
        }
        return direction_map.get(direction, "N")

    def is_valid_move(self, pos: tuple[int, int], env: WarehouseEnv) -> bool:
        """Check if position is valid (within bounds and not a wall)."""
        r, c = pos
        if r < 0 or c < 0 or r >= env.height or c >= env.width:
            return False
        return env.grid[r][c] != "#"

    def get_valid_adjacent_moves(
        self, robot_pos: tuple[int, int], env: WarehouseEnv
    ) -> list[str]:
        """Get all valid 4-directional moves from current position."""
        valid = []
        moves = {"N": (-1, 0), "E": (0, 1), "S": (1, 0), "W": (0, -1)}
        for action, (dr, dc) in moves.items():
            next_pos = (robot_pos[0] + dr, robot_pos[1] + dc)
            if self.is_valid_move(next_pos, env):
                valid.append(action)
        return valid

    def get_action(self, obs: dict, env: WarehouseEnv | None = None) -> str:
        """
        Apply reflex rules to select action.

        Condition-Action Rules:
        1. If at pickup position and no item -> PICK
        2. If at dropoff position and has item -> DROP
        3. Compute direction to goal
        4. Move in that direction (4 cardinal + 8-point rules)
        5. If blocked, move to closest valid direction
        6. If no valid moves, WAIT

        Args:
            obs: Observation dict with robot_pos, has_item, pickup_pos, dropoff_pos
            env: Environment reference for wall checking

        Returns:
            Action string: one of ["N", "E", "S", "W", "PICK", "DROP", "WAIT"]
        """
        robot_pos = obs["robot_pos"]
        has_item = obs["has_item"]
        pickup_pos = obs["pickup_pos"]
        dropoff_pos = obs["dropoff_pos"]

        if env is not None:
            self.env = env

        if self.env is None:
            return "WAIT"

        # Rule 1: At pickup position without item
        if not has_item and robot_pos == pickup_pos:
            return "PICK"

        # Rule 2: At dropoff position with item
        if has_item and robot_pos == dropoff_pos:
            return "DROP"

        # Determine goal
        goal = dropoff_pos if has_item else pickup_pos

        # Rule 3: No goal available
        if goal is None:
            return "WAIT"

        # Rule 4: Compute direction to goal (8 directions)
        direction = self.compute_direction(robot_pos, goal)

        # Rule 5: Convert direction to primary action
        primary_action = self.direction_to_action(direction)

        # Rule 6: Check if primary action is valid
        moves = {"N": (-1, 0), "E": (0, 1), "S": (1, 0), "W": (0, -1)}
        dr, dc = moves[primary_action]
        next_pos = (robot_pos[0] + dr, robot_pos[1] + dc)

        if self.is_valid_move(next_pos, self.env):
            return primary_action

        # Rule 7: Fallback to secondary directions (prefer action along that axis)
        # For NE, try N then E; for SE try S then E; etc.
        fallback_map = {
            "NE": ["N", "E"],
            "SE": ["S", "E"],
            "SW": ["S", "W"],
            "NW": ["N", "W"],
            "N": ["E", "W"],
            "E": ["N", "S"],
            "S": ["E", "W"],
            "W": ["N", "S"],
        }

        fallback_actions = fallback_map.get(direction, [])
        for action in fallback_actions:
            dr, dc = moves[action]
            next_pos = (robot_pos[0] + dr, robot_pos[1] + dc)
            if self.is_valid_move(next_pos, self.env):
                return action

        # Rule 8: No preferred direction works, take any valid move
        valid_moves = self.get_valid_adjacent_moves(robot_pos, self.env)
        if valid_moves:
            return valid_moves[0]

        # Rule 9: Truly stuck
        return "WAIT"


def _infer_empty_symbol(env: WarehouseEnv) -> str:
    """Best-effort guess for empty cell symbol."""
    for r in range(env.height):
        for c in range(env.width):
            cell = env.grid[r][c]
            if cell not in ("#", "P", "D"):
                return cell
    return "."


def _update_grid_pickup_dropoff(
    env: WarehouseEnv, pickup_pos: tuple[int, int], dropoff_pos: tuple[int, int]
) -> None:
    """Update grid markers if the environment renders from env.grid."""
    empty_symbol = _infer_empty_symbol(env)
    # Convert grid to list of lists if it's a string
    if isinstance(env.grid[0], str):
        grid_list = [list(row) for row in env.grid]
    else:
        grid_list = [list(row) if isinstance(row, str) else row for row in env.grid]
    
    for r in range(env.height):
        for c in range(env.width):
            if grid_list[r][c] in ("P", "D"):
                grid_list[r][c] = empty_symbol
    pr, pc = pickup_pos
    dr, dc = dropoff_pos
    grid_list[pr][pc] = "P"
    grid_list[dr][dc] = "D"
    
    env.grid = [''.join(row) for row in grid_list]


def _randomize_pickup_dropoff(env: WarehouseEnv, obs: dict, rng: random.Random) -> dict:
    """Randomize pickup/dropoff to empty cells each run."""
    empty = []
    for r in range(env.height):
        for c in range(env.width):
            if env.grid[r][c] != "#":
                empty.append((r, c))
    robot_pos = obs.get("robot_pos")
    if robot_pos in empty:
        empty.remove(robot_pos)

    if len(empty) < 2:
        return obs

    pickup_pos = rng.choice(empty)
    empty.remove(pickup_pos)
    dropoff_pos = rng.choice(empty)

    if hasattr(env, "set_pickup_dropoff"):
        env.set_pickup_dropoff(pickup_pos, dropoff_pos)  # type: ignore
    elif hasattr(env, "pickup_pos") and hasattr(env, "dropoff_pos"):
        env.pickup_pos = pickup_pos
        env.dropoff_pos = dropoff_pos

    if hasattr(env, "grid"):
        _update_grid_pickup_dropoff(env, pickup_pos, dropoff_pos)

    obs["pickup_pos"] = pickup_pos
    obs["dropoff_pos"] = dropoff_pos
    return obs


def main():
    """Example: run the reflex agent."""
    from warehouse_viz import replay_animation

    env = WarehouseEnv()
    agent = ReflexAgent()

    obs = env.reset()
    obs = _randomize_pickup_dropoff(env, obs, random.Random())
    agent.reset()

    frames = []
    metrics = {"rewards": [], "battery": [], "dist_pickup": [], "dist_dropoff": []}

    total_reward = 0
    step = 0

    while True:
        frames.append(env.render_grid())

        action = agent.get_action(obs, env)

        obs, reward, terminated, truncated, info = env.step(action)
        total_reward += reward

        metrics["rewards"].append(reward)
        metrics["battery"].append(obs["battery"])

        pickup_pos = obs["pickup_pos"]
        dropoff_pos = obs["dropoff_pos"]
        robot_pos = obs["robot_pos"]
        if (
            pickup_pos is not None
            and isinstance(pickup_pos, tuple)
            and isinstance(robot_pos, tuple)
        ):
            dist = abs(robot_pos[0] - pickup_pos[0]) + abs(robot_pos[1] - pickup_pos[1])
            metrics["dist_pickup"].append(dist)
        if (
            dropoff_pos is not None
            and isinstance(dropoff_pos, tuple)
            and isinstance(robot_pos, tuple)
        ):
            dist = abs(robot_pos[0] - dropoff_pos[0]) + abs(
                robot_pos[1] - dropoff_pos[1]
            )
            metrics["dist_dropoff"].append(dist)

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
