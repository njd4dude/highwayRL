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
    saved = json.loads(path.read_text(encoding="utf-8"))
    decisions = []
    for correction in saved["corrections"]:  # one per crash
        decisions.extend(correction["decisions"])  # one per key press
    if not decisions:
        raise ValueError(f"{path} has no corrections yet")

    observations, actions, rewards, next_observations, dones = [], [], [], [], []
    for decision in decisions:
        observations.append(decision["obs"])
        actions.append(decision["action"])
        rewards.append(decision["reward"])
        next_observations.append(decision["next_obs"])
        dones.append(decision["terminated"])
    return dict(
        observations=np.array(observations, dtype=np.float32),
        actions=np.array(actions, dtype=np.int64),
        rewards=np.array(rewards, dtype=np.float32),
        next_observations=np.array(next_observations, dtype=np.float32),
        dones=np.array(dones, dtype=np.float32),
    )


class DemoDQN(DQN):
    """A DQN that also learns from a teacher's moves. Call `set_demos` before `learn`."""

    def set_demos(self, demos: dict[str, np.ndarray], batch: int, margin: float, weight: float) -> None:
        self.demos = {}
        for key, value in demos.items():
            self.demos[key] = th.as_tensor(value, device=self.device)
        self.demo_batch = batch
        self.margin = margin
        self.margin_weight = weight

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

            # The margin loss, on the corrections only (the last rows of the batch).
            # For one correction with Q-values [1.0, 2.0, 0.5, ...] and the teacher's move 0:
            # add the margin to every move but the teacher's -> [1.0, 2.8, 1.3, ...],
            # take the best of those (2.8), and subtract the teacher's own Q (1.0): loss 1.8.
            demo_q = q[-self.demo_batch:]
            teacher = demo["actions"][:, None]
            margins = th.full_like(demo_q, self.margin).scatter(1, teacher, 0.0)  # margin everywhere, 0 on the teacher's move
            best_with_margin = (demo_q + margins).max(dim=1).values
            teacher_q = demo_q.gather(1, teacher).flatten()
            margin_loss = (best_with_margin - teacher_q).mean()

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
