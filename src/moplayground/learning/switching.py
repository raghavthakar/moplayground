"""Hypervolume monitors for phase switching."""

from collections import deque
import numpy as np
from moplayground.learning.phase_control import Plateau


class SwitchDetector:
    def __init__(self, min_steps, patience=5, relative_gain=.01, window=1):
        self.plateau = Plateau(min_steps, patience, relative_gain, 1e-6)
        self.values = deque(maxlen=window)
        self.score = 0.0

    def update(self, step, score, ready=True):
        if not np.isfinite(score):
            raise ValueError('Nonfinite switching score')
        self.values.append(float(score))
        self.score = float(np.median(self.values))
        if not ready or self.score <= 0 or len(self.values) < self.values.maxlen:
            self.plateau.stale = 0
            return False
        return self.plateau.update(step, self.score)


class MonitoredEvaluator:
    """Fix archive resets or evaluate a separate panel without advancing reporting RNG."""

    def __init__(self, evaluator, key, monitor=None):
        self.evaluator, self.key, self.monitor = evaluator, key, monitor

    def run_evaluation(self, params, training_metrics):
        if self.monitor is None:
            self.evaluator._key = self.key
        metrics = self.evaluator.run_evaluation(params, training_metrics)
        if self.monitor is not None:
            self.monitor._key = self.key
            measured = self.monitor.run_evaluation(params, {})
            metrics['switching_rewards'] = measured['reward']
        return metrics


def validate_switching(config):
    ap = config.alternating_params
    s = ap.get('minimal_switching')
    if (not ap.get('minimal_transfer', True) or ap.get('minimal_addon') is not None
            or ap.get('rollin') is not None or ap.get('transfer_actor', False)
            or ap.get('update_rnd_during_finetune', False) or ap.get('minimal_gate', 'better') != 'better'):
        raise ValueError('Switching requires the better-teacher gate without auxiliary updates.')
    if len(config.env_config.reward.optimization.objectives) != 2:
        raise ValueError('The fixed monitor preference grid requires two objectives')
    if not config.env_config.reward.get('episodic_threshold', {}).get('enabled', False):
        raise ValueError('Archive monitoring requires enabled episodic thresholds')
    if s is None:
        return  # Fixed budgets without a separate evaluation panel.
    if set(s) != {'mode', 'explore_min_steps', 'finetune_min_steps', 'patience', 'relative_gain'}:
        raise ValueError('Unexpected minimal_switching fields')
    if s.mode not in ('fixed', 'explore', 'finetune', 'both'):
        raise ValueError('Unknown switching mode')
    phases = ap.fixed_schedule.get('phases', [])
    if len(phases) not in (1, 2) or len(s.explore_min_steps) != len(phases):
        raise ValueError('Switching requires one or two explicit cycles with matching minima')
    if len(phases) == 1 and s.mode != 'explore':
        raise ValueError('Single-switch runs only stop initial exploration')
    for minimum, cap in zip(s.explore_min_steps, [p[0] for p in phases]):
        if not 0 < minimum <= cap:
            raise ValueError('Invalid exploration switching minimum')
    if not 0 < s.finetune_min_steps <= phases[0][1]:
        raise ValueError('Invalid finetuning switching minimum')
    if (isinstance(s.patience, bool) or not isinstance(s.patience, int)
            or s.patience < 1 or not np.isfinite(s.relative_gain) or s.relative_gain < 0):
        raise ValueError('Invalid switching patience/tolerance')
