"""End-to-end explore -> behavioral-clone -> finetune migration, one run.

A single sample budget is split between two phases of one MOHopper run:

  1. Exploration: IntrinsicPPO maximizes RND novelty (reward is replaced by
     novelty) and records an unlock archive of extrinsic (run, jump) return
     vectors with their checkpoints.
  2. Migration: a subset of the exploration Pareto archive is distilled into a
     cold MORLAX hypernetwork by behavioral cloning. Each teacher's preference
     label is read from its POSITION on the Pareto front (its objective vector
     normalized to the simplex) -- no hand assignment.
     3. Finetuning: MORLAX trains for the rest of the budget, its policy
     initialized from the BC hypernetwork and the observation normalizer that
     hypernetwork was cloned under. With a BC init, the critic warms up for
     ``critic_warmup_epochs`` while policy weights and their Adam state stay
     fixed.

Both phases reuse ``train_policy`` verbatim (phase 2 via a ``handle_params``
override that injects the BC init), so nothing about either trainer is forked.
"""

from __future__ import annotations

import copy
import functools
import json
import traceback
from pathlib import Path

import jax
import numpy as np
import pandas as pd
from brax.training.acme import running_statistics
from minimal_mjx.utils.config import create_config_dict

from moplayground.moppo import bc, factory, teacher_demos
from moplayground.learning.training import mo_wrapper, setup_morlax, train_policy


def pref_from_objectives(objectives, scale=None) -> np.ndarray:
    """Preference = the policy's scale-normalized position on the Pareto front.

    Negative objective returns are clipped to 0 before normalizing. When
    ``scale`` (e.g. per-objective archive maximum) is provided, each objective
    is divided by its positive scale first so objectives with larger numerical
    units (e.g. Humanoid energy vs speed) do not crush the preference weight of
    smaller-scale objectives. A degenerate all-zero vector falls back to a
    uniform preference.
    """
    o = np.clip(np.asarray(objectives, dtype=float), 0.0, None)
    if scale is not None:
        s = np.asarray(scale, dtype=float)
        denom = np.where(s > 0.0, s, 1.0)
        o = o / denom
    total = o.sum()
    if total <= 0.0:
        return np.ones_like(o) / len(o)
    return o / total


def select_archive_teachers(explore_dir, labels, selection='nondominated', max_teachers=0):
    """Read the exploration archive and pick teachers to migrate.

    Returns a list of ``(ckpt_step, ckpt_path, objective_vector, preference)``.
    Members are grouped by checkpoint (one policy per eval step); a policy's
    objective vector is the mean of its archived return rows, and preference
    labels are normalized by the per-objective maximum across the archive.
    """
    explore_dir = Path(explore_dir)
    csv_path = explore_dir / 'archive.csv'
    if not csv_path.exists():
        print(
            f'[migration] No archive at {csv_path}: exploration produced no '
            'threshold unlocks. Skipping BC (cold MORLAX init).'
        )
        return []
    df = pd.read_csv(csv_path)
    if df.empty:
        print(f'[migration] Empty archive at {csv_path}. Skipping BC (cold init).')
        return []
    if selection == 'nondominated':
        subset = df[df['nondominated'] == 1]
        if len(subset) == 0:
            subset = df
    elif selection == 'all':
        subset = df
    else:
        raise ValueError(f"Unknown selection '{selection}'. Use 'nondominated' or 'all'.")

    labels = list(labels)
    raw_candidates = []
    for ckpt_step, group in subset.groupby('ckpt_step'):
        ckpt = explore_dir / 'archive' / 'ckpts' / f'{int(ckpt_step):012d}'
        if not ckpt.is_dir():
            continue
        objectives = group[labels].mean().to_numpy(dtype=float)
        raw_candidates.append((int(ckpt_step), str(ckpt), objectives))
    if not raw_candidates:
        print(
            f'[migration] No archived checkpoints under {explore_dir}/archive/ckpts. '
            'Skipping BC (cold init).'
        )
        return []

    obj_matrix = np.stack([obj for (_s, _c, obj) in raw_candidates], axis=0)
    archive_scale = np.clip(obj_matrix, 0.0, None).max(axis=0)
    teachers = [
        (step, ckpt, objectives, pref_from_objectives(objectives, scale=archive_scale))
        for (step, ckpt, objectives) in raw_candidates
    ]

    teachers.sort(key=lambda t: t[3][0])  # ascending by first-objective share
    if max_teachers and len(teachers) > max_teachers:
        idx = np.linspace(0, len(teachers) - 1, max_teachers).round().astype(int)
        teachers = [teachers[i] for i in sorted(set(idx.tolist()))]
    return teachers


def build_bc_init(config, env, explore_dir, run=None):
    """Distill selected exploration teachers into a MORLAX hypernetwork (BC).

    Returns ``(hypernetwork_params, normalizer, eval_report)``. Both the
    hypernetwork and the demo-fitted observation normalizer seed
    ``morlax.train`` (they are a matched pair). Either params object is
    ``None`` if exploration produced no usable teachers (finetuning then
    falls back to a cold MORLAX init). ``eval_report`` captures cold vs
    post-BC rollout metrics at fixed preferences for analysis.
    """
    mp = config.migration_params
    labels = list(config.env_config.reward.optimization.labels)
    seed = int(config.learning_params.base_ppo_params.seed)
    episode_length = int(config.learning_params.base_ppo_params.episode_length)
    action_repeat = int(config.learning_params.base_ppo_params.action_repeat)
    thr_cfg = config.env_config.reward.get('episodic_threshold', None)
    thresholds = list(thr_cfg.thresholds) if thr_cfg and thr_cfg.get('enabled') else None
    hv_ref = config.get('hv_ref_point_max', None)
    if hv_ref is not None:
        hv_ref = [float(x) for x in hv_ref]

    teachers_info = select_archive_teachers(
        explore_dir,
        labels,
        selection=mp.get('selection', 'nondominated'),
        max_teachers=int(mp.get('max_teachers', 0)),
    )
    if not teachers_info:
        print('[migration] No teachers -> cold MORLAX init (BC skipped).')
        report = {'skipped': True, 'reason': 'no_teachers'}
        if run is not None:
            run.log({'bc/skipped': 1}, step=0)
        return None, None, report
    print(f'Migrating {len(teachers_info)} teacher(s) from {explore_dir}:')
    for step, _ckpt, objectives, pref in teachers_info:
        objs = ', '.join(f'{l}={v:.1f}' for l, v in zip(labels, objectives))
        w = [round(float(x), 3) for x in pref]
        print(f'  step {step}: {objs} -> w={w}')

    if run is not None:
        import wandb

        table = wandb.Table(columns=['ckpt_step'] + labels + ['w'])
        for step, _ckpt, objectives, pref in teachers_info:
            table.add_data(
                int(step),
                *[float(x) for x in objectives],
                [round(float(x), 4) for x in pref],
            )
        run.log({
            'bc/teachers': table,
            'bc/num_teachers': len(teachers_info),
        }, step=0)

    teacher_specs = [
        teacher_demos.TeacherSpec(
            name=f'm@{step}', checkpoint=ckpt, preference=pref.tolist()
        )
        for (step, ckpt, _objectives, pref) in teachers_info
    ]

    demo_env = mo_wrapper(env, episode_length=episode_length, action_repeat=action_repeat)
    num_episodes = int(mp.demos.num_episodes)
    min_action_std = float(mp.demos.get('min_action_std', 0.35))
    max_action_std = float(mp.demos.get('max_action_std', 0.75))
    max_abs_obs = float(mp.demos.get('max_abs_obs', 1e4))
    filter_unlocking = bool(mp.demos.get('filter_unlocking', True))
    pref_jitter_std = float(mp.bc.get('pref_jitter_std', 0.05))

    buffer = teacher_demos.demo_buffer_to_jax(
        teacher_demos.collect_all_teachers(
            demo_env,
            teacher_specs,
            num_episodes=num_episodes,
            episode_length=episode_length,
            action_repeat=action_repeat,
            seed=seed,
            min_action_std=min_action_std,
            max_action_std=max_action_std,
            max_abs_obs=max_abs_obs,
            filter_unlocking=filter_unlocking,
        )
    )

    obs_dim = int(buffer['observation']['state'].shape[-1])
    num_objectives = len(labels)
    network_params = dict(config.learning_params.morlax_params.network_params)
    networks = factory.make_morlax_networks(
        observation_size={'state': (obs_dim,)},
        action_size=env.action_size,
        num_objectives=num_objectives,
        key=jax.random.PRNGKey(seed),
        preprocess_observations_fn=running_statistics.normalize,
        **network_params,
    )
    normalizer = bc.build_normalizer(buffer)
    num_transitions = int(buffer['raw_action'].shape[0])
    bc_steps = int(mp.bc.steps)
    bc_batch = int(mp.bc.batch_size)
    bc_lr = float(mp.bc.lr)
    print(f'Behavioral cloning {num_transitions} transitions into the MORLAX hypernetwork...')
    normalizer_count = int(num_transitions)
    count = getattr(normalizer, 'count', None)
    if count is not None:
        if hasattr(count, 'hi'):
            normalizer_count = int(count.hi) * (2 ** 32) + int(count.lo)
        else:
            normalizer_count = int(count)
    if run is not None:
        run.log({
            'bc/num_transitions': num_transitions,
            'bc/normalizer_count': normalizer_count,
            'bc/steps': bc_steps,
            'bc/batch_size': bc_batch,
            'bc/lr': bc_lr,
        }, step=0)

    eval_prefs = bc.standard_eval_preferences(num_objectives)
    teacher_prefs = [pref for (_s, _c, _o, pref) in teachers_info]
    teacher_objs = [obj for (_s, _c, obj, _p) in teachers_info]
    # Dedupe while preserving order: standard anchors + teacher labels.
    seen = set()
    all_prefs = []
    for p in eval_prefs + teacher_prefs:
        key = tuple(np.round(np.asarray(p, dtype=float), 6).tolist())
        if key not in seen:
            seen.add(key)
            all_prefs.append(np.asarray(p, dtype=float))

    # BC evals below are diagnostics only (they measure the head-start). The
    # actual policy init comes from pretrain_hypernetwork, so an eval failure
    # must never abort the run and waste the explore phase -- it degrades to a
    # NaN-filled report and finetuning proceeds.
    def _safe_eval(label, fn):
        try:
            return fn()
        except Exception as exc:
            print(f'[migration] BC eval "{label}" failed (finetune continues): {exc}')
            traceback.print_exc()
            return {
                'error': str(exc), 'hypervolume': float('nan'),
                'sparsity': float('nan'), 'num_points': 0,
                'forward_max': float('nan'), 'jump_max': float('nan'),
            }

    cold_params = networks.hypernetwork.init(jax.random.PRNGKey(seed))
    print('Evaluating cold hypernetwork (pre-BC)...')
    cold_eval = _safe_eval('cold', lambda: bc.evaluate_hypernetwork(
        networks, normalizer, cold_params, demo_env,
        all_prefs, episode_length=episode_length, action_repeat=action_repeat,
        seed=seed, thresholds=thresholds, ref_point_max=hv_ref,
    ))
    bc._log_eval_report(run, 'bc/cold/eval', cold_eval, step=0)

    hypernet_params = bc.pretrain_hypernetwork(
        networks,
        normalizer,
        buffer,
        steps=bc_steps,
        batch_size=bc_batch,
        lr=bc_lr,
        seed=seed,
        pref_jitter_std=pref_jitter_std,
        run=run,
    )

    print('Evaluating BC hypernetwork (post-BC, pre-finetune)...')
    post_eval = _safe_eval('post_bc', lambda: bc.evaluate_hypernetwork(
        networks, normalizer, hypernet_params, demo_env,
        all_prefs, episode_length=episode_length, action_repeat=action_repeat,
        seed=seed + 1, thresholds=thresholds, ref_point_max=hv_ref,
    ))
    teacher_eval = _safe_eval('teachers', lambda: bc.evaluate_hypernetwork(
        networks, normalizer, hypernet_params, demo_env,
        teacher_prefs, episode_length=episode_length, action_repeat=action_repeat,
        seed=seed + 2, thresholds=thresholds,
        teacher_objectives=teacher_objs, ref_point_max=hv_ref,
    ))
    bc._log_eval_report(run, 'bc/eval', post_eval, step=bc_steps)
    bc._log_eval_report(run, 'bc/eval/teachers', teacher_eval, step=bc_steps)

    def _gain(key):
        return post_eval.get(key, float('nan')) - cold_eval.get(key, float('nan'))

    if run is not None:
        run.log({
            'bc/eval/hypervolume_gain': _gain('hypervolume'),
            'bc/eval/jump_gain': _gain('jump_max'),
            'bc/eval/forward_gain': _gain('forward_max'),
        }, step=bc_steps)

    eval_report = {
        'skipped': False,
        'num_teachers': len(teachers_info),
        'num_transitions': num_transitions,
        'cold': cold_eval,
        'post_bc': post_eval,
        'teachers': teacher_eval,
        'gain': {
            'hypervolume': _gain('hypervolume'),
            'jump_max': _gain('jump_max'),
            'forward_max': _gain('forward_max'),
        },
    }
    return hypernet_params, normalizer, eval_report


def train_migration(config, env, eval_env, run_factory=None):
    """Run explore -> BC -> finetune as a single budget-split pipeline.

    Each phase logs to its OWN W&B run so their step axes never collide; all runs
    share a ``group`` (the run name) so they stay together in the UI.
    ``run_factory(phase, group)`` returns a fresh run (or ``None`` to skip W&B).
    Phases: ``explore``, ``bc``, ``finetune``.

    The finetune run's W&B step is ``explore_env_steps + finetune_step``. Group
    charts that plot baseline against finetune then share a total-frames axis.
    Archive checkpoints stay on the phase-local step.
    """
    config = create_config_dict(config)
    if config.get('alternating_params') is not None:
        from moplayground.learning.alternating import train_alternating
        return train_alternating(config, env, eval_env, run_factory=run_factory)

    mp = config.migration_params
    base_name = config.name
    group = base_name

    def _phase_run(phase):
        return run_factory(phase, group) if run_factory is not None else None

    # --- Phase 1/3: exploration (IntrinsicPPO), builds the unlock archive. ---
    explore_cfg = copy.deepcopy(config)
    explore_cfg.algorithm = 'intrinsic_ppo'
    explore_cfg.name = f'{base_name}/explore'
    explore_cfg.learning_params.base_ppo_params.num_timesteps = int(mp.explore_steps)
    print(f'=== Migration explore: {int(mp.explore_steps)} steps ===')
    explore_run = _phase_run('explore')
    explore_steps_seen = []
    train_policy(
        explore_cfg, env, eval_env, run=explore_run, steps_out=explore_steps_seen,
    )
    # Last progress callback is the trainer's final env-step count (it can
    # overshoot the requested budget by one unroll). Fall back to the config
    # budget if exploration exited before any eval.
    explore_env_steps = (
        int(explore_steps_seen[-1]) if explore_steps_seen else int(mp.explore_steps)
    )
    print(f'[migration] explore consumed {explore_env_steps} env steps')
    if explore_run is not None:
        explore_run.finish()
    explore_dir = Path(config.save_dir) / f'{base_name}/explore'

    # --- Phase 2/3: BC-distill archive teachers into the MORLAX policy init. ---
    print('=== Migration BC: distill archive teachers into MORLAX init ===')
    bc_run = _phase_run('bc')
    init_hypernetwork_params, init_normalizer_params, bc_eval = build_bc_init(
        config, env, explore_dir, run=bc_run,
    )
    bc_eval_path = Path(config.save_dir) / base_name / 'bc_eval.json'
    bc_eval_path.parent.mkdir(parents=True, exist_ok=True)
    bc_eval_path.write_text(json.dumps(bc_eval, indent=2) + '\n')
    if bc_run is not None:
        bc_run.finish()

    # --- Phase 3/3: MORLAX finetuning from the BC init (MORLAX unchanged). ---
    finetune_cfg = copy.deepcopy(config)
    finetune_cfg.algorithm = 'morlax'
    finetune_cfg.name = f'{base_name}/finetune'
    finetune_cfg.learning_params.base_ppo_params.num_timesteps = int(mp.finetune_steps)

    critic_warmup_epochs = int(mp.get('critic_warmup_epochs', 2))

    def handle_params(cfg):
        train_fn, network_factory = setup_morlax(cfg)
        train_kwargs = dict(
            init_hypernetwork_params=init_hypernetwork_params,
            init_normalizer_params=init_normalizer_params,
        )
        if init_hypernetwork_params is not None:
            train_kwargs['critic_warmup_epochs'] = critic_warmup_epochs
        train_fn = functools.partial(train_fn, **train_kwargs)
        return train_fn, network_factory

    print(
        f'=== Migration finetune: {int(mp.finetune_steps)} steps '
        f'(W&B step offset {explore_env_steps}) ==='
    )
    finetune_run = _phase_run('finetune')
    if finetune_run is not None:
        payload = {'migration/explore_env_steps': explore_env_steps}
        if not bc_eval.get('skipped'):
            post = bc_eval.get('post_bc', {})
            payload.update({
                'migration/bc_init_hypervolume': post.get('hypervolume', float('nan')),
                'migration/bc_init_forward_max': post.get('forward_max', float('nan')),
                'migration/bc_init_jump_max': post.get('jump_max', float('nan')),
                'migration/bc_init_unlock_both': post.get('unlock_both', float('nan')),
                'migration/bc_hypervolume_gain': bc_eval.get('gain', {}).get(
                    'hypervolume', float('nan')
                ),
                'migration/bc_normalizer_seeded': int(
                    init_normalizer_params is not None
                ),
            })
        finetune_run.log(payload, step=explore_env_steps)
    result = train_policy(
        finetune_cfg, env, eval_env, run=finetune_run, handle_params=handle_params,
        log_step_offset=explore_env_steps,
    )
    if finetune_run is not None:
        finetune_run.finish()
    return result
