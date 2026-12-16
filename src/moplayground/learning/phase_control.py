"""PPO update budgets and plateau detection."""

from dataclasses import dataclass
import math


def epoch_lengths(timesteps, quantum, interval):
    """Split the budget into evaluation intervals of whole PPO updates."""
    updates = int(timesteps) // int(quantum)
    if updates < 1 or interval < quantum:
        raise ValueError('Budget and evaluation interval must allow a PPO update.')
    per_eval = int(interval) // int(quantum)
    full, tail = divmod(updates, per_eval)
    return [per_eval] * full + ([tail] if tail else [])


@dataclass
class Plateau:
    """Count evaluations without significant improvement after min_steps."""

    min_steps: int
    patience: int
    relative_gain: float = 0.01
    absolute_gain: float = 1e-6
    best: float | None = None
    stale: int = 0

    def __post_init__(self):
        if self.min_steps < 0 or self.patience < 1:
            raise ValueError('min_steps must be nonnegative and patience positive.')
        if self.relative_gain < 0 or self.absolute_gain < 0:
            raise ValueError('Progress tolerances must be nonnegative.')

    def update(self, step, score):
        score = float(score)
        if not math.isfinite(score):
            raise ValueError(f'Nonfinite switching score at step {step}: {score}')
        tolerance = max(self.absolute_gain, abs(self.best or 0) * self.relative_gain)
        if self.best is None or score > self.best + tolerance:
            self.best, self.stale = score, 0
        elif step >= self.min_steps and step > 0:
            self.stale += 1
        else:
            self.stale = 0
        return step >= self.min_steps and self.stale >= self.patience


def explicit_schedule(total, phases, quantum):
    """Round cumulative boundaries to avoid losing a partial update at each phase."""
    values = [v for pair in phases for v in pair]
    if (not phases or any(len(pair) != 2 for pair in phases)
            or any(isinstance(v, bool) or not isinstance(v, int) or v <= 0 for v in values)
            or sum(values) != total):
        raise ValueError('Explicit schedule needs positive integer E/F pairs summing to total_steps.')
    spent = 0
    rounded = []
    for value in values:
        updates = (spent + value) // quantum - spent // quantum
        rounded.append(updates * quantum)
        spent += value
    if min(rounded) < quantum:
        raise ValueError('Each explicit phase must allow a PPO update.')
    return list(zip(rounded[::2], rounded[1::2]))
