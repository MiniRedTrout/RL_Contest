import gymnasium as gym
import numpy as np
from tqdm.auto import tqdm

from .config import settings


def make_env(seed_value: int | None = None):
    env = gym.make("Acrobot-v1")
    if seed_value is not None:
        env.reset(seed=seed_value)
        env.action_space.seed(seed_value)
    return env


def discretize_state(observation: np.ndarray) -> tuple[int, int, int, int]:
    cos1, sin1, cos2, sin2, omega1, omega2 = observation
    theta1 = np.arctan2(sin1, cos1)
    theta2 = np.arctan2(sin2, cos2)
    theta1_bin = int(np.floor((theta1 + np.pi) / (2 * np.pi) * settings.N_THETA_BINS))
    theta2_bin = int(np.floor((theta2 + np.pi) / (2 * np.pi) * settings.N_THETA_BINS))
    omega1_bin = int(np.floor(
        (np.clip(omega1, -settings.OMEGA1_LIMIT, settings.OMEGA1_LIMIT) + settings.OMEGA1_LIMIT)
        / (2 * settings.OMEGA1_LIMIT) * settings.N_OMEGA1_BINS
    ))
    omega2_bin = int(np.floor(
        (np.clip(omega2, -settings.OMEGA2_LIMIT, settings.OMEGA2_LIMIT) + settings.OMEGA2_LIMIT)
        / (2 * settings.OMEGA2_LIMIT) * settings.N_OMEGA2_BINS
    ))
    return (
        int(np.clip(theta1_bin, 0, settings.N_THETA_BINS - 1)),
        int(np.clip(theta2_bin, 0, settings.N_THETA_BINS - 1)),
        int(np.clip(omega1_bin, 0, settings.N_OMEGA1_BINS - 1)),
        int(np.clip(omega2_bin, 0, settings.N_OMEGA2_BINS - 1)),
    )


def get_epsilon(episode: int) -> float:
    fraction = min(episode / settings.EPSILON_DECAY_EPISODES, 1.0)
    return settings.EPSILON_START + fraction * (settings.EPSILON_END - settings.EPSILON_START)


class Agent:
    def __init__(self, env, gamma: float = 1.0):
        self.env = env
        self.gamma = gamma

    def action(self, state) -> int:
        raise NotImplementedError

    def train(self) -> None:
        raise NotImplementedError


class TemporalDifference(Agent):
    def __init__(self, env, gamma: float = settings.GAMMA):
        super().__init__(env, gamma)
        self.n_actions = self.env.action_space.n

    def action_explore(self, state, epsilon: float) -> int:
        if np.random.random() < epsilon:
            return int(np.random.randint(self.n_actions))
        return self.action(state)

    def unroll(self, alpha: float, epsilon: float, seed_value: int) -> float:
        raise NotImplementedError

    def train(
        self,
        alpha: float | None = None,
        n_train: int | None = None,
    ):
        if alpha is None:
            alpha = settings.ALPHA
        if n_train is None:
            n_train = settings.N_EPISODES

        np.random.seed(settings.SEED)
        returns = []
        progress = tqdm(range(n_train), desc="Training", unit="episode")

        for episode in progress:
            episode_return = self.unroll(
                alpha=alpha,
                epsilon=get_epsilon(episode),
                seed_value=settings.SEED + episode,
            )
            returns.append(episode_return)

            if (episode + 1) % 10_000 == 0:
                progress.set_postfix(
                    epsilon=f"{get_epsilon(episode):.3f}",
                    mean_return=f"{np.mean(returns[-1000:]):.2f}",
                )

        progress.close()
        return returns


class DoubleQLearning(TemporalDifference):
    def __init__(self, env, gamma: float = settings.GAMMA):
        super().__init__(env, gamma)
        table_shape = (
            settings.N_THETA_BINS,
            settings.N_THETA_BINS,
            settings.N_OMEGA1_BINS,
            settings.N_OMEGA2_BINS,
            self.n_actions,
        )
        self.q_values_1 = np.zeros(table_shape, dtype=np.float32)
        self.q_values_2 = np.zeros_like(self.q_values_1)

    def reset(self) -> None:
        self.q_values_1.fill(0)
        self.q_values_2.fill(0)

    def action(self, state) -> int:
        values = self.q_values_1[state] + self.q_values_2[state]
        best_actions = np.flatnonzero(values == values.max())
        return int(np.random.choice(best_actions))

    def update_q_value(
        self,
        state,
        action: int,
        reward: float,
        next_state,
        alpha: float,
        terminated: bool,
    ) -> None:
        if np.random.random() < 0.5:
            q = self.q_values_1
            other_q = self.q_values_2
        else:
            q = self.q_values_2
            other_q = self.q_values_1

        if terminated:
            target = reward
        else:
            next_action = int(np.argmax(q[next_state]))
            target = reward + self.gamma * other_q[next_state + (next_action,)]

        index = state + (action,)
        q[index] += alpha * (target - q[index])

    def unroll(self, alpha: float, epsilon: float, seed_value: int) -> float:
        observation, _ = self.env.reset(seed=seed_value)
        state = discretize_state(observation)
        episode_return = 0.0

        for _ in range(settings.MAX_STEPS):
            action = self.action_explore(state, epsilon)
            observation, reward, terminated, truncated, _ = self.env.step(action)
            next_state = discretize_state(observation)
            episode_return += reward
            self.update_q_value(state, action, reward, next_state, alpha, terminated)
            state = next_state

            if terminated or truncated:
                break

        return episode_return


def train_agent():
    env = make_env(settings.SEED)
    agent = DoubleQLearning(env)
    returns = agent.train()
    env.close()
    return agent.q_values_1, agent.q_values_2, returns


def evaluate_agent(q1, q2, episodes: int = 100) -> float:
    env = make_env(settings.SEED + 10_000)
    scores = []

    for episode in range(episodes):
        observation, _ = env.reset(seed=settings.SEED + 10_000 + episode)
        state = discretize_state(observation)
        total_reward = 0.0

        for _ in range(settings.MAX_STEPS):
            action = int(np.argmax(q1[state] + q2[state]))
            observation, reward, terminated, truncated, _ = env.step(action)
            state = discretize_state(observation)
            total_reward += reward

            if terminated or truncated:
                break

        scores.append(total_reward)

    env.close()
    mean_return = float(np.mean(scores))
    print(f"evaluation_mean_return={mean_return}")
    print(f"evaluation_std_return={np.std(scores)}")
    return mean_return


def main():
    q1, q2, _ = train_agent()
    evaluate_agent(q1, q2)
    np.savez_compressed(settings.MODEL_PATH, q1=q1, q2=q2)
    print(f"Модель сохранена в ={settings.MODEL_PATH}")


if __name__ == "__main__":
    main()
