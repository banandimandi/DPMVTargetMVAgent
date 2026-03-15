from grid_world import GridWorldEnv
from learner import DPLearner
from plot import plot_best_action_heatmap


def main():
    env = GridWorldEnv(render_mode="human", size=5)
    env.reset() ## target_location only initialized in reset. is_terminal() fails if reset() is not called here
    learner = DPLearner(env)

    V, policy = learner.policy_iteration()
    plot_best_action_heatmap(policy, grid_size=env.size, target_pos=(4, 4))

    for episode in range(1, 50):
        state, info = env.reset()
        done = False

        while not done:
            state = ((tuple(state["agent"])), (tuple(state["target"]))
                     )
            action = max(policy[state], key = policy[state].get)

            observation, reward, terminated, truncated, info = env.step(action)
            done = terminated or truncated

            state = observation

if __name__ == "__main__":
    main()


