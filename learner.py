import numpy as np


class DPLearner():
    def __init__(self, env):
        self.env = env
        self.theta = 1e-6
        self.grid_size = env.size
        self.V = np.zeros((self.grid_size, self.grid_size, self.grid_size,
                           self.grid_size))  # Initializes value function, values are arbitrary
        self.policy = {}
        self.policy_stable = True

        self.state_space = [((i, j), (m, n))
                            for i in range(self.grid_size)
                            for j in range(self.grid_size)
                            for m in range(self.grid_size)
                            for n in range(self.grid_size)]
        """ assigning uniform probability distribution """
        for state in self.state_space:
            self.policy[state] = {
                a: .25 for a in range(self.env.action_space.n)
            }

    def _policy_evaluation(self):

        while True:
            delta = 0
            for state in self.state_space:
                if self.env.is_terminal(state):
                    continue

                agent_pos = state[0]
                target_pos = state[1]
                v = self.V[agent_pos[0], agent_pos[1], target_pos[0], target_pos[1]]

                new_v = 0

                for action, action_prob in self.policy[state].items():
                    outcome = self.env.transition(state, action)
                    for trans_prob, next_state, reward in outcome:
                        next_agent_pos = next_state[0]
                        next_target_pos = next_state[1]
                        new_v += action_prob * trans_prob * (reward + self.env.gamma * self.V[next_agent_pos[0], next_agent_pos[1],
                        next_target_pos[0], next_target_pos[1]])
                self.V[agent_pos[0], agent_pos[1], target_pos[0], target_pos[1]] = new_v
                delta = max(delta, abs(v - self.V[agent_pos[0], agent_pos[1], target_pos[0], target_pos[1]]))
            if delta < self.theta:
                break
        return self.V

    def _policy_improvement(self):
        self.policy_stable = True
        for state in self.state_space:

            action_values = {}
            if self.env.is_terminal(state):
                continue
            for action in range(self.env.action_space.n):
                outcome = self.env.transition(state, action)
                action_values[action] = 0
                for trans_prob, next_state, reward in outcome:
                    agent_pos = next_state[0]

                    target_pos = next_state[1]
                    action_values[action] += trans_prob * (reward + self.env.gamma * self.V[agent_pos[0], agent_pos[1], target_pos[0], target_pos[1]])
            best_action = max(action_values, key=action_values.get)
            if best_action != max(self.policy[state], key=self.policy[state].get):
                self.policy[state] = {a: 1 if a == best_action else 0 for a in range(self.env.action_space.n)}
                self.policy_stable = False
            else:
                continue
        return self.policy_stable

    def policy_iteration(self):
        while True:
            self._policy_evaluation()
            self._policy_improvement()
            if self.policy_stable:
                break
        return self.V, self.policy
