"""PPO: improve a policy from batches of its own experience."""
import numpy as np
import torch
from torch import nn


def mlp(n_in, n_out, gain):
    net = nn.Sequential(nn.Linear(n_in, 256), nn.ELU(), nn.Linear(256, 256), nn.ELU(), nn.Linear(256, n_out))
    for layer, g in zip(net[::2], (2 ** 0.5, 2 ** 0.5, gain)):
        nn.init.orthogonal_(layer.weight, g)
        nn.init.zeros_(layer.bias)
    return net


class Policy(nn.Module):
    def __init__(self, n_obs, n_act):
        super().__init__()
        self.actor, self.critic = mlp(n_obs, n_act, 0.01), mlp(n_obs, 1, 1.0)
        self.log_std = nn.Parameter(torch.zeros(n_act))
        # Running mean and variance of what is sensed, so every input has a similar scale.
        self.register_buffer("mean", torch.zeros(n_obs))
        self.register_buffer("var", torch.ones(n_obs))
        self.register_buffer("count", torch.tensor(1e-4))

    def scale(self, obs):
        return ((obs - self.mean) / (self.var + 1e-8).sqrt()).clamp(-10, 10)

    def update_scale(self, obs):
        n, delta = len(obs), obs.mean(0) - self.mean
        total = self.count + n
        self.var = (self.var * self.count + obs.var(0, unbiased=False) * n
                    + delta ** 2 * self.count * n / total) / total
        self.mean = self.mean + delta * n / total
        self.count = total

    def dist(self, scaled):
        return torch.distributions.Normal(self.actor(scaled), self.log_std.clamp(-3, 0.5).exp())

    def value(self, scaled):
        return self.critic(scaled).squeeze(-1)

    @torch.no_grad()
    def act(self, obs):
        """Best action for each row of numpy observations, without exploration noise."""
        return self.actor(self.scale(torch.as_tensor(obs, dtype=torch.float32))).numpy()


def advantages(rewards, values, last_values, terminated, done, gamma, lam):
    """How much better each action did than expected (GAE). `last_values` are the values
    of the states reached, before any restart, so a time limit does not count as failure."""
    out, running = torch.zeros_like(rewards), 0.0
    for t in reversed(range(len(rewards))):
        delta = rewards[t] + gamma * last_values[t] * ~terminated[t] - values[t]
        running = delta + gamma * lam * ~done[t] * running
        out[t] = running
    return out


def train(env, policy, total_steps, seed, on_batch, horizon=64, epochs=5, minibatch=4096,
          lr=3e-4, gamma=0.995, lam=0.95, entropy=0.002, target_kl=0.015):
    """Train in place. `on_batch(steps, finished, reached)` is called after each batch with
    the number of attempts that ended and how many of them reached the goal. Returns the
    number of gradient updates made."""
    torch.manual_seed(seed)
    optimizer = torch.optim.Adam(policy.parameters(), lr=lr, eps=1e-5)
    obs = torch.as_tensor(env.observe(), dtype=torch.float32)
    policy.update_scale(obs)
    updates = 0
    for steps in range(env.n * horizon, total_steps + 1, env.n * horizon):
        raw, S, A, L, V, V_last, R, TERM, DONE = ([] for _ in range(9))
        with torch.no_grad():
            for _ in range(horizon):
                scaled = policy.scale(obs)
                dist = policy.dist(scaled)
                action = dist.sample()
                next_obs, reward, terminated, truncated, last = env.step(action.numpy())
                raw.append(obs), S.append(scaled), A.append(action)
                L.append(dist.log_prob(action).sum(-1)), V.append(policy.value(scaled))
                V_last.append(policy.value(policy.scale(torch.as_tensor(last, dtype=torch.float32))))
                R.append(torch.as_tensor(reward, dtype=torch.float32))
                TERM.append(torch.as_tensor(terminated)), DONE.append(torch.as_tensor(terminated | truncated))
                obs = torch.as_tensor(next_obs, dtype=torch.float32)
        S, A, L, V, V_last, R, TERM, DONE = map(torch.stack, (S, A, L, V, V_last, R, TERM, DONE))
        adv = advantages(R, V, V_last, TERM, DONE, gamma, lam)
        target = (adv + V).flatten()
        S, A, L, adv = S.flatten(0, 1), A.flatten(0, 1), L.flatten(), adv.flatten()
        adv = (adv - adv.mean()) / (adv.std() + 1e-8)

        kl = 0.0
        for _ in range(epochs):
            for i in torch.randperm(len(S)).split(minibatch):
                dist = policy.dist(S[i])
                log_ratio = dist.log_prob(A[i]).sum(-1) - L[i]
                ratio = log_ratio.exp()
                policy_loss = -torch.min(ratio * adv[i], ratio.clamp(0.8, 1.2) * adv[i]).mean()
                value_loss = (policy.value(S[i]) - target[i]).pow(2).mean()
                loss = policy_loss + value_loss - entropy * dist.entropy().sum(-1).mean()
                optimizer.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(policy.parameters(), 1.0)
                optimizer.step()
                updates += 1
                kl = ((ratio - 1) - log_ratio).mean().item()
            # Keep every batch at the same number of updates; adjust the step size instead.
            factor = 1 / 1.3 if kl > 2 * target_kl else 1.3 if kl < target_kl / 2 else 1
            for group in optimizer.param_groups:
                group["lr"] = float(np.clip(group["lr"] * factor, 1e-5, 1e-3))
        policy.update_scale(torch.cat(raw))
        on_batch(steps, int(DONE.sum()), int((TERM & (R > 0)).sum()))
    return updates
