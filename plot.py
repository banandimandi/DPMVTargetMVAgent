import matplotlib.pyplot as plt
import numpy as np


def plot_best_action_heatmap(policy, grid_size, target_pos=(4, 4)):
    """
    Heatmap of greedy best actions for one fixed target position.

    Encodes actions as:
    0 = right
    1 = up    (in your code logic; visually down in pygame)
    2 = left
    3 = down  (in your code logic; visually up in pygame)
    """

    action_grid = np.full((grid_size, grid_size), np.nan)

    for x in range(grid_size):
        for y in range(grid_size):
            agent_pos = (x, y)
            state = (agent_pos, target_pos)

            if agent_pos == target_pos:
                continue

            best_action = max(policy[state], key=policy[state].get)
            action_grid[y, x] = best_action

    fig, ax = plt.subplots(figsize=(6, 6))
    im = ax.imshow(action_grid, origin="upper", vmin=0, vmax=3)

    for x in range(grid_size):
        for y in range(grid_size):
            if (x, y) == target_pos:
                ax.text(x, y, "G", ha="center", va="center", fontsize=14, fontweight="bold")
            else:
                val = action_grid[y, x]
                if not np.isnan(val):
                    ax.text(x, y, str(int(val)), ha="center", va="center")

    ax.set_title(f"Best action heatmap for target = {target_pos}")
    ax.set_xticks(range(grid_size))
    ax.set_yticks(range(grid_size))

    cbar = fig.colorbar(im, ax=ax, ticks=[0, 1, 2, 3])
    cbar.ax.set_yticklabels(["right", "up", "left", "down"])

    plt.show()