"""Alternate exploration, behavioral cloning and MORLAX finetuning."""

import copy
import functools
import json
from pathlib import Path

import jax
import numpy as np
from minimal_mjx.utils.config import create_config_dict

from moplayground.learning.phase_control import explicit_schedule
from moplayground.learning.switching import SwitchDetector, validate_switching
from moplayground.learning.training import setup_intrinsic_ppo, setup_morlax, train_policy
from moplayground.learning.transfer import transfer_teachers
from moplayground.utils.pareto import compute_pareto_statistics
from moplayground.utils.plotting import plot_mo_progress


def _write_json(path, value):
    temporary = path.with_suffix('.tmp')
    temporary.write_text(json.dumps(value, indent=2) + '\n')
    temporary.replace(path)


def validate_config(config):
    ap = config.alternating_params
    bp = config.learning_params.base_ppo_params
    mp = config.migration_params
    q = int(bp.batch_size * bp.num_minibatches * bp.unroll_length * bp.action_repeat)
    fixed = ap.get('fixed_schedule', {})
    if 'phases' not in fixed:
        raise ValueError('Alternating training requires explicit E/F phase budgets.')
    explicit_schedule(ap.total_steps, fixed.phases, q)
    validate_switching(config)
    if ap.get('final_finetune_steps', 0) != 0:
        raise ValueError('Explicit schedules require final_finetune_steps=0.')
    if int(ap.eval_interval_steps) < q:
        raise ValueError('Evaluation interval must allow one PPO update.')
    for kind in ('explore', 'finetune'):
        phase = ap.get(kind, {})
        if phase.get('stop_on_plateau') or phase.get('max_steps') is not None:
            raise ValueError('Configure early stopping under minimal_switching.')
    if not isinstance(mp.get('transfer_bc_normalizer', False), bool):
        raise ValueError('transfer_bc_normalizer must be boolean.')
    if mp.get('max_teachers', 0) != 0:
        raise ValueError('Set max_teachers to zero for alternating training.')
    steps = ap.get('minimal_later_bc_steps', mp.bc.steps)
    if isinstance(steps, bool) or not isinstance(steps, int) or steps < 1:
        raise ValueError('minimal_later_bc_steps must be positive integer.')
    if mp.bc.batch_size < 2 or mp.bc.steps < 1 or mp.demos.num_episodes < 1:
        raise ValueError('Invalid BC/demo budget.')
    if bp.get('num_resets_per_eval', 0) or config.mo2so.enabled:
        raise ValueError('Alternating training requires MO rewards and no forced evaluation resets.')
    if not bp.normalize_observations or not bp.deterministic_eval:
        raise ValueError('Alternating training requires normalized observations and deterministic evaluation.')
    # Shape checks alone cannot catch a mismatched action distribution or activation.
    defaults = dict(policy_hidden_layer_sizes=(32,) * 4, policy_obs_key='state',
                    distribution_type='tanh_normal', noise_std_type='scalar',
                    init_noise_std=1.0, state_dependent_std=False)
    mo = config.learning_params.morlax_params.network_params
    ex = config.learning_params.intrinsic_ppo_params.network_params
    for key, default in defaults.items():
        left, right = mo.get(key, default), ex.get(key, default)
        if key == 'policy_hidden_layer_sizes':
            left, right = tuple(left), tuple(right)
        if left != right:
            raise ValueError(f'MORLAX/explorer actor setting differs: {key}')
    if mo.get('activation') != ex.get('activation'):
        raise ValueError('MORLAX/explorer activations must match.')
    if mo.get('policy_obs_key', 'state') != 'state':
        raise ValueError('Teacher BC currently requires policy_obs_key=state.')
    return q


def train_alternating(config, env, eval_env, run_factory=None):
    """Resume learner state between cycles and reset the optimizer after BC."""
    config = create_config_dict(config)
    quantum = validate_config(config)
    if jax.device_count() != 1 or jax.process_count() != 1:
        raise ValueError('The alternating experiment currently supports one device/host.')
    ap, bp = config.alternating_params, config.learning_params.base_ppo_params
    switching = ap.get('minimal_switching')
    root = Path(config.save_dir) / config.name
    if root.exists() and any(root.iterdir()):
        raise FileExistsError(f'Run directory is not empty: {root}')
    root.mkdir(parents=True, exist_ok=True)
    total = int(ap.total_steps) // quantum * quantum
    schedule = explicit_schedule(ap.total_steps, ap.fixed_schedule.phases, quantum)
    seed = int(bp.seed)
    explorer_state = morlax_state = None
    ledger = {'config': config.to_dict(), 'requested_training_steps': int(ap.total_steps),
              'effective_training_budget': total, 'training_steps': 0, 'demo_env_steps': 0,
              'evaluation_env_steps': 0,
              'phases': []}
    ledger['fixed_schedule'] = [dict(explore_steps=e, finetune_steps=f) for e, f in schedule]
    spent = 0
    warmup_epochs = 0
    result = None

    def run_phase(kind, budget, overrides, final=False):
        nonlocal spent, result
        cfg = copy.deepcopy(config)
        phase = f'cycle-{cycle:03d}-{kind}'
        cfg.name = f'{config.name}/{phase}'
        cfg.algorithm = 'intrinsic_ppo' if kind == 'explore' else 'morlax'
        cfg.learning_params.base_ppo_params.num_timesteps = int(budget)
        cfg.learning_params.base_ppo_params.seed = seed + cycle * 100 + (0 if kind == 'explore' else 1)
        plateau = None
        detector = None
        if switching is not None and (kind == 'explore' or len(schedule) > 1):
            minimum = (switching.explore_min_steps[cycle] if kind == 'explore'
                       else switching.finetune_min_steps)
            detector = SwitchDetector(minimum, switching.patience,
                                      switching.relative_gain, 1 if kind == 'explore' else 3)
        reason = 'budget'
        should_stop = False
        evaluations = []
        captured = []
        run = run_factory(phase, config.name) if run_factory else None

        def progress(run, num_steps, metrics, save_dir, training_data):
            nonlocal should_stop, reason, plateau
            rewards = np.asarray(metrics['reward'], dtype=float)
            if rewards.ndim != 2 or not np.isfinite(rewards).all():
                raise ValueError('Expected a finite matrix of evaluation rewards.')
            if kind == 'explore':
                score = float(metrics['archive/hypervolume'])
                ready = metrics['archive/num_nondominated'] > 0
            else:
                if detector is not None:
                    # Average four resets for each of the 21 preference weights.
                    rewards = np.asarray(metrics.pop('switching_rewards')).reshape(4, 21, -1).mean(axis=0)
                score = float(compute_pareto_statistics(
                    rewards, ref_point_max=config.get('hv_ref_point_max')).hypervolume)
                ready = score > 0
            if detector is not None:
                stalled = detector.update(num_steps, score, ready)
                plateau = detector.plateau
                enabled = switching.mode in ('both', kind)
                should_stop = stalled and not final and enabled
                metrics['switching/raw_hypervolume'] = score
                metrics['switching/filtered_hypervolume'] = detector.score
                metrics['switching/ready'] = int(ready)
            else:
                should_stop = False
            if should_stop:
                reason = 'plateau'
            metrics.update({'alternating/global_training_steps': spent + int(num_steps),
                            'alternating/progress_score': score,
                            'alternating/stale_evals': plateau.stale if plateau else 0})
            evaluations.append({'phase_steps': int(num_steps), 'global_steps': spent + int(num_steps),
                                'score': score, 'stale_evals': plateau.stale if plateau else 0,
                                'accepted_reference': plateau.best if plateau else None,
                                'filtered_score': detector.score if detector else score})
            plot_mo_progress(num_steps=spent + int(num_steps), metrics=metrics, save_dir=save_dir,
                             training_data=training_data, run=run)

        def handle(cfg):
            setup = setup_intrinsic_ppo if kind == 'explore' else setup_morlax
            fn, network_factory = setup(cfg)
            monitor_options = ({'switching_monitor_seed': seed + 1000000}
                               if detector is not None else {})
            return functools.partial(
                fn, **overrides, **monitor_options, state_callback=captured.append,
                eval_interval_steps=int(ap.eval_interval_steps),
                stop_fn=lambda step, metrics: should_stop,
            ), network_factory

        try:
            result = train_policy(cfg, env, eval_env, run=run, handle_params=handle, progress_fn=progress)
        finally:
            if run is not None:
                run.finish()
        state = captured[0]
        actual = int(result[2]['training/phase_steps'])
        if (switching is None or switching.mode == 'fixed') and actual != budget:
            raise RuntimeError('Trainer did not complete the fixed phase budget.')
        if actual <= 0 or actual > budget or spent + actual > total:
            raise RuntimeError('Trainer violated the alternating step budget.')
        spent += actual
        ledger['evaluation_env_steps'] += (len(evaluations)
            * int(bp.get('num_eval_envs', 128))
            * (int(bp.episode_length) // int(bp.action_repeat)) * int(bp.action_repeat))
        if detector is not None and kind == 'finetune':
            monitor_steps = len(evaluations) * 84 * int(bp.episode_length)
            ledger['monitor_env_steps'] = ledger.get('monitor_env_steps', 0) + monitor_steps
            ledger['evaluation_env_steps'] += monitor_steps
        directory = Path(cfg.save_dir) / cfg.name
        ledger['phases'].append({'phase': phase, 'kind': kind, 'requested_steps': int(budget),
                                 'actual_steps': actual, 'global_steps': spent, 'reason': reason,
                                 'final': final, 'evaluations': evaluations})
        ledger['training_steps'] = spent
        _write_json(root / 'alternating.json', ledger)
        return state, directory

    for cycle, (explore_budget, finetune_budget) in enumerate(schedule):
        explorer_state, explore_dir = run_phase(
            'explore', explore_budget,
            {'initial_state': explorer_state})
        bc_run = run_factory(f'cycle-{cycle:03d}-bc', config.name) if run_factory else None
        try:
            normalizer, hyperparams, report = transfer_teachers(
                config, env, explore_dir, morlax_state,
                seed + cycle * 100 + 2, bc_run)
        finally:
            if bc_run is not None:
                bc_run.finish()
        ledger['evaluation_env_steps'] += report.get('gate_eval_env_steps', 0)
        ledger['demo_env_steps'] += report['demo_env_steps']
        _write_json(root / f'cycle-{cycle:03d}-bc.json', report)
        _write_json(root / 'alternating.json', ledger)
        initial_morlax = morlax_state if report['skipped'] else None
        final = cycle == len(schedule) - 1
        budget = total - spent if final else finetune_budget
        if initial_morlax is None:
            warmup_epochs = (int(config.migration_params.get('critic_warmup_epochs', 2))
                             if hyperparams is not None else 0)
        morlax_state, _ = run_phase('finetune', budget, {
            'initial_state': initial_morlax,
            'init_hypernetwork_params': hyperparams,
            'init_normalizer_params': normalizer,
            'critic_warmup_epochs': warmup_epochs,
        }, final=final)
    ledger['unused_training_steps'] = int(ap.total_steps) - spent
    ledger['completed'] = True
    _write_json(root / 'alternating.json', ledger)
    return result
