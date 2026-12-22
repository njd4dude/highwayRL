"""Train a DQN on rewards and on a teacher's moves together (DQfD's margin loss).

A teacher's moves are corrections from correct_crashes.py: in each situation the
model once crashed from, the move that got through. Every gradient step trains
on a normal batch from the replay buffer plus a few of these, and adds a second
loss on the corrections only:

    margin loss = max over moves of (Q(move) + margin if it isn't the teacher's)  -  Q(teacher's move)

It is 0 once the teacher's move scores highest by at least `margin`, and
otherwise pushes the teacher's move up and the strongest other move down. The
usual TD loss also covers the corrections' own transitions, so their scores stay
tied to real rewards (Hester et al. 2018, "Deep Q-learning from Demonstrations").
"""
import json
from pathlib import Path

import numpy as np
import torch as th
import torch.nn.functional as F
from stable_baselines3 import DQN


def load_corrections(path: Path) -> dict[str, np.ndarray]:
    """Every corrected decision in a corrections.json, as arrays."""
    decisions = [d for c in json.loads(path.read_text(encoding="utf-8"))["corrections"] for d in c["decisions"]]
    if not decisions:
        raise ValueError(f"{path} has no corrections yet")
    return dict(
        observations=np.array([d["obs"] for d in decisions], dtype=np.float32),
        actions=np.array([d["action"] for d in decisions], dtype=np.int64),
        rewards=np.array([d["reward"] for d in decisions], dtype=np.float32),
        next_observations=np.array([d["next_obs"] for d in decisions], dtype=np.float32),
        dones=np.array([d["terminated"] for d in decisions], dtype=np.float32),
    )


class DemoDQN(DQN):
    """A DQN that also learns from a teacher's moves. Call `set_demos` before `learn`."""

    def set_demos(self, demos: dict[str, np.ndarray], batch: int, margin: float, weight: float) -> None:
        self.demos = {key: th.as_tensor(value, device=self.device) for key, value in demos.items()}
        self.demo_batch, self.margin, self.margin_weight = batch, margin, weight

    def train(self, gradient_steps: int, batch_size: int = 100) -> None:
        # As DQN.train, plus `demo_batch` corrections in every batch and the margin loss on them.
        self.policy.set_training_mode(True)
        self._update_learning_rate(self.policy.optimizer)
        n_demos = len(self.demos["actions"])
        td_losses, margin_losses, agree = [], [], []
        for _ in range(gradient_steps):
            replay = self.replay_buffer.sample(batch_size, env=self._vec_normalize_env)
            pick = th.randint(n_demos, (self.demo_batch,), device=self.device)
            demo = {key: value[pick] for key, value in self.demos.items()}
            observations = th.cat([replay.observations, demo["observations"]])
            actions = th.cat([replay.actions.long().flatten(), demo["actions"]])
            rewards = th.cat([replay.rewards.flatten(), demo["rewards"]])
            next_observations = th.cat([replay.next_observations, demo["next_observations"]])
            dones = th.cat([replay.dones.flatten(), demo["dones"]])

            with th.no_grad():
                next_q = self.q_net_target(next_observations).max(dim=1).values
                target = rewards + (1 - dones) * self.gamma * next_q
            q = self.q_net(observations)
            td_loss = F.smooth_l1_loss(q.gather(1, actions[:, None]).flatten(), target)

            demo_q = q[-self.demo_batch:]
            teacher = demo["actions"][:, None]
            margins = th.full_like(demo_q, self.margin).scatter(1, teacher, 0.0)
            margin_loss = ((demo_q + margins).max(dim=1).values - demo_q.gather(1, teacher).flatten()).mean()

            loss = td_loss + self.margin_weight * margin_loss
            self.policy.optimizer.zero_grad()
            loss.backward()
            th.nn.utils.clip_grad_norm_(self.policy.parameters(), self.max_grad_norm)
            self.policy.optimizer.step()
            td_losses.append(td_loss.item())
            margin_losses.append(margin_loss.item())
            agree.append((demo_q.argmax(dim=1) == demo["actions"]).float().mean().item())

        self._n_updates += gradient_steps
        self.logger.record("train/n_updates", self._n_updates, exclude="tensorboard")
        self.logger.record("train/loss", np.mean(td_losses))
        self.logger.record("train/margin_loss", np.mean(margin_losses))
        self.logger.record("train/teacher_agreement", np.mean(agree))  # share of corrections where it picks the teacher's move
