"""
Compare agents: run multiple episodes, collect statistics, and visualize results.
"""

import random
import numpy as np
import matplotlib.pyplot as plt
from warehouse_env import WarehouseEnv
from warehouse_agent_greedy import GreedyManhattanAgent
from warehouse_agent_reflex import ReflexAgent

try:
    import run_episode as _run_episode_module
except Exception:
    _run_episode_module = None


def _try_run_episode(run_episode_func, agent, env) -> None:
    """Best-effort call into run_episode.py for visualization."""
    try:
        run_episode_func(agent, env)
        return
    except TypeError:
        pass
    try:
        run_episode_func(env, agent)
        return
    except TypeError:
        pass
    try:
        run_episode_func(agent=agent, env=env)
        return
    except TypeError:
        pass
    try:
        run_episode_func(env=env, agent=agent)
        return
    except TypeError:
        return


def run_agent_episodes(
    agent,
    env_class,
    num_episodes: int = 10,
    visualize_each_episode: bool = False,
    randomize: bool = False,
) -> dict:
    """
    Run an agent for multiple episodes and collect statistics.

    Args:
        agent: Agent instance with reset() and get_action(obs, env) methods
        env_class: Environment class to instantiate
        num_episodes: Number of episodes to run
        visualize_each_episode: Whether to visualize each episode

    Returns:
        Dictionary with keys:
            - 'success_rate': float (0-1), fraction of episodes that completed
            - 'episode_lengths': list[int], steps per episode
            - 'total_rewards': list[float], cumulative reward per episode
            - 'final_batteries': list[float], battery level at episode end
            - 'mean_reward': float, average reward per episode
            - 'mean_length': float, average episode length
            - 'mean_battery': float, average final battery
            - 'terminated_count': int, number of episodes that ended due to termination
            - 'truncated_count': int, number of episodes that ended due to truncation
    """
    success_count = 0
    terminated_count = 0
    truncated_count = 0
    episode_lengths = []
    total_rewards = []
    final_batteries = []

    rng = np.random.default_rng()
    for episode_idx in range(num_episodes):
        seed = int(rng.integers(0, 1_000_000_000))

        if visualize_each_episode and _run_episode_module is not None:
            env_viz = env_class()
            try:
                random.seed(seed)
                env_viz.reset(randomize=randomize)
            except TypeError:
                env_viz.reset()
            agent.reset()
            run_episode_func = getattr(_run_episode_module, "run_episode", None)
            if callable(run_episode_func):
                _try_run_episode(run_episode_func, agent, env_viz)

        env = env_class()
        try:
            random.seed(seed)
            obs = env.reset(randomize=randomize)
        except TypeError:
            obs = env.reset()
        agent.reset()

        total_reward = 0.0
        step = 0
        terminated = False
        truncated = False

        while True:
            action = agent.get_action(obs, env)
            obs, reward, terminated, truncated, info = env.step(action)
            total_reward += reward
            step += 1

            if terminated or truncated:
                break

        # Episode finished
        episode_lengths.append(step)
        total_rewards.append(total_reward)
        final_batteries.append(obs["battery"])

        # Check success: agent completed pickup and dropoff
        if terminated:  # terminated = True when all tasks done
            success_count += 1
            terminated_count += 1
        elif truncated:
            truncated_count += 1

        print(
            f"Episode {episode_idx + 1}/{num_episodes} (seed={seed}): Steps={step}, Reward={total_reward:.2f}, Battery={obs['battery']:.2f}, "
            f"Terminated={terminated}, Truncated={truncated}"
        )

    # Compute statistics
    success_rate = success_count / num_episodes if num_episodes > 0 else 0.0

    results = {
        "success_rate": success_rate,
        "episode_lengths": episode_lengths,
        "total_rewards": total_rewards,
        "final_batteries": final_batteries,
        "mean_reward": float(np.mean(total_rewards)),
        "mean_length": float(np.mean(episode_lengths)),
        "mean_battery": float(np.mean(final_batteries)),
        "std_reward": float(np.std(total_rewards)),
        "std_length": float(np.std(episode_lengths)),
        "std_battery": float(np.std(final_batteries)),
        "terminated_count": terminated_count,
        "truncated_count": truncated_count,
    }

    return results


def visualize_agent_comparison(
    stats_dict1: dict,
    stats_dict2: dict,
    agent_names: tuple[str, str] = ("Agent 1", "Agent 2"),
) -> None:
    """
    Create comparison visualization of two agents.

    Args:
        stats_dict1: Statistics dict from run_agent_episodes()
        stats_dict2: Statistics dict from run_agent_episodes()
        agent_names: Tuple of (name1, name2) for labeling

    Creates 3 subplots:
        1. Bar chart of success rates
        2. Box plots of episode lengths
        3. Histograms of final battery levels
    """
    name1, name2 = agent_names

    fig, axes = plt.subplots(1, 3, figsize=(15, 5))

    # Subplot 1: Success Rate (bar chart)
    ax1 = axes[0]
    success_rates = [stats_dict1["success_rate"], stats_dict2["success_rate"]]
    bars = ax1.bar(
        [name1, name2], success_rates, color=["#3498db", "#e74c3c"], alpha=0.7
    )
    ax1.set_ylabel("Success Rate")
    ax1.set_title("Success Rate Comparison")
    ax1.set_ylim(0, 1.05)
    for bar, rate in zip(bars, success_rates):
        height = bar.get_height()
        ax1.text(
            bar.get_x() + bar.get_width() / 2.0,
            height,
            f"{rate:.2%}",
            ha="center",
            va="bottom",
        )

    # Subplot 2: Episode Lengths (box plots)
    ax2 = axes[1]
    lengths_data = [stats_dict1["episode_lengths"], stats_dict2["episode_lengths"]]
    bp = ax2.boxplot(lengths_data, labels=[name1, name2], patch_artist=True)
    for patch, color in zip(bp["boxes"], ["#3498db", "#e74c3c"]):
        patch.set_facecolor(color)
        patch.set_alpha(0.7)
    ax2.set_ylabel("Episode Length (steps)")
    ax2.set_title("Episode Length Distribution")
    ax2.grid(axis="y", alpha=0.3)

    # Subplot 3: Final Battery Levels (histograms)
    ax3 = axes[2]
    batteries1 = stats_dict1["final_batteries"]
    batteries2 = stats_dict2["final_batteries"]

    bins = 15
    ax3.hist(batteries1, bins=bins, alpha=0.6, label=name1, color="#3498db")
    ax3.hist(batteries2, bins=bins, alpha=0.6, label=name2, color="#e74c3c")
    ax3.set_xlabel("Final Battery Level")
    ax3.set_ylabel("Frequency")
    ax3.set_title("Final Battery Level Distribution")
    ax3.legend()
    ax3.grid(axis="y", alpha=0.3)

    plt.tight_layout()
    plt.show()


def print_agent_statistics(stats: dict, agent_name: str = "Agent") -> None:
    """
    Pretty-print agent statistics.

    Args:
        stats: Statistics dict from run_agent_episodes()
        agent_name: Name of agent for labeling
    """
    print(f"\n{'=' * 60}")
    print(f"Statistics for {agent_name}")
    print(f"{'=' * 60}")
    print(f"Success Rate:        {stats['success_rate']:.2%}")
    print(
        f"Mean Episode Length: {stats['mean_length']:.1f} ± {stats['std_length']:.1f} steps"
    )
    print(
        f"Mean Total Reward:   {stats['mean_reward']:.2f} ± {stats['std_reward']:.2f}"
    )
    print(
        f"Mean Final Battery:  {stats['mean_battery']:.2f} ± {stats['std_battery']:.2f}"
    )
    print(f"Terminated Episodes: {stats['terminated_count']}")
    print(f"Truncated Episodes:  {stats['truncated_count']}")
    print(f"{'=' * 60}\n")


def main():
    """Run both agents and compare performance."""
    NUM_EPISODES = 50
    print(f"Running each agent for {NUM_EPISODES} episodes...")
    print("Running Greedy Agent...")
    greedy_agent = GreedyManhattanAgent()
    greedy_stats = run_agent_episodes(
        greedy_agent,
        WarehouseEnv,
        num_episodes=NUM_EPISODES,
        visualize_each_episode=True,
        randomize=True,
    )
    print_agent_statistics(greedy_stats, "GreedyManhattanAgent")

    print("\nRunning Reflex Agent...")
    reflex_agent = ReflexAgent()
    reflex_stats = run_agent_episodes(
        reflex_agent,
        WarehouseEnv,
        num_episodes=NUM_EPISODES,
        visualize_each_episode=True,
        randomize=True,
    )
    print_agent_statistics(reflex_stats, "ReflexAgent")

    print("\nGenerating comparison visualization...")
    visualize_agent_comparison(greedy_stats, reflex_stats, ("Greedy", "Reflex"))


if __name__ == "__main__":
    main()
