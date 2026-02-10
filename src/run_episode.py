"""
Single-episode runner for the greedy Manhattan warehouse agent.
- Initializes environment and agent with random starting position
- Steps through one full episode
- Replays animation with metrics
- Logs performance statistics
"""

from warehouse_env import WarehouseEnv
from warehouse_agent_greedy import GreedyManhattanAgent
from warehouse_viz import replay_animation
import matplotlib.pyplot as plt


def run_episode(
    randomize: bool = True,
    max_steps: int = 200,
    battery: int = 200,
    verbose: bool = True,
) -> dict:
    """
    Run a single episode of the warehouse task.

    Args:
        randomize: Whether to randomize pickup/dropoff positions and start location
        max_steps: Maximum steps per episode
        battery: Initial battery level
        verbose: Whether to print step-by-step logs

    Returns:
        Dictionary with episode statistics (reward, battery, steps, frames, metrics)
    """
    # Initialize environment with random start
    env = WarehouseEnv(max_steps=max_steps, battery=battery)
    agent = GreedyManhattanAgent(loop_history_size=10, escape_steps=5)

    # Reset environment (randomize starting position and goal locations)
    obs = env.reset(randomize=randomize)
    agent.reset()

    # Storage for visualization
    frames = []
    metrics = {
        "rewards": [],
        "battery": [],
        "dist_pickup": [],
        "dist_dropoff": [],
    }

    # Episode tracking
    total_reward = 0.0
    step_count = 0

    if verbose:
        print("=" * 70)
        print("WAREHOUSE EPISODE STARTED")
        print("=" * 70)
        print(f"Initial position: {obs['robot_pos']}")
        print(f"Pickup location: {obs['pickup_pos']}")
        print(f"Dropoff location: {obs['dropoff_pos']}")
        print(f"Initial battery: {obs['battery']}")
        print("-" * 70)

    # Run episode until termination or truncation
    while True:
        # Capture frame for visualization
        frames.append(env.render_grid())

        # Agent selects action
        action = agent.get_action(obs, env)

        # Environment step
        obs, reward, terminated, truncated, info = env.step(action)
        total_reward += reward
        step_count += 1

        # Log metrics
        metrics["rewards"].append(reward)
        metrics["battery"].append(obs["battery"])

        if obs["pickup_pos"]:
            metrics["dist_pickup"].append(
                agent.manhattan_distance(obs["robot_pos"], obs["pickup_pos"])
            )
        if obs["dropoff_pos"]:
            metrics["dist_dropoff"].append(
                agent.manhattan_distance(obs["robot_pos"], obs["dropoff_pos"])
            )

        # Verbose logging
        if verbose:
            has_item = obs["has_item"]
            status = "CARRYING" if has_item else "SEARCHING"
            print(
                f"Step {step_count:3d} | Action: {action:5s} | "
                f"Pos: {str(obs['robot_pos']):10s} | "
                f"Status: {status:5s} | "
                f"Reward: {reward:6.2f} | "
                f"Total: {total_reward:7.2f} | "
                f"Battery: {obs['battery']:3d}"
            )

        # Check termination
        if terminated:
            if verbose:
                print("-" * 70)
                print(
                    f"✓ TASK COMPLETED! Item successfully dropped at {obs['robot_pos']}"
                )
            break

        if truncated:
            if verbose:
                print("-" * 70)
                print("✗ Episode truncated (battery depleted or max steps reached)")
            break

    # Final statistics
    final_battery = obs["battery"]

    if verbose:
        print("=" * 70)
        print("EPISODE SUMMARY")
        print("=" * 70)
        print(f"Total Reward:     {total_reward:8.2f}")
        print(f"Final Battery:    {final_battery:8d}")
        print(f"Episode Length:   {step_count:8d}")
        print(f"Task Completed:   {terminated}")
        print("=" * 70)

    return {
        "total_reward": total_reward,
        "final_battery": final_battery,
        "steps": step_count,
        "task_completed": terminated,
        "frames": frames,
        "metrics": metrics,
    }


def main():
    """Run single episode and display animation."""
    # Run episode with random initialization
    results = run_episode(randomize=True, verbose=True)

    # Display animation with metrics
    print("\nLaunching animation replay...")
    print("Controls: SPACE to pause/resume, LEFT/RIGHT arrows to step through frames")
    replay_animation(
        results["frames"],
        results["metrics"],
        interval_ms=150,
        speed=1.0,
    )
    plt.show()


if __name__ == "__main__":
    main()
