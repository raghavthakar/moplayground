"""Transfer archive teachers that improve utility at their assigned preferences."""

import jax
import numpy as np
from brax.training.acme import running_statistics

from moplayground.learning.migration import build_bc_init, select_archive_teachers
from moplayground.learning.training import mo_wrapper
from moplayground.moppo import acting, bc, factory, teacher_demos


def _networks(config, env, normalizer):
    return factory.make_morlax_networks(
        observation_size=jax.tree_util.tree_map(lambda x: x.shape, normalizer.mean),
        action_size=env.action_size,
        num_objectives=len(config.env_config.reward.optimization.objectives),
        key=jax.random.PRNGKey(int(config.learning_params.base_ppo_params.seed)),
        preprocess_observations_fn=running_statistics.normalize,
        **dict(config.learning_params.morlax_params.network_params),
    )


def policy_return(env, policy, preference, seed, episodes, length, repeat):
    """Deterministic, matched-reset evaluation using the existing episodic metric wrapper."""
    from moplayground.learning.wrappers import MultiObjectiveEvalWrapper
    wrapped = MultiObjectiveEvalWrapper(env)
    key = jax.random.PRNGKey(seed)
    state = wrapped.reset(jax.random.split(key, episodes))
    @jax.jit
    def evaluate(state):
        final = acting.generate_unroll(wrapped, state, policy, preference, key,
                                      unroll_length=length // repeat)[0]
        return final.info['eval_metrics'].episode_metrics['reward'].mean(axis=0)
    result = np.asarray(evaluate(state), dtype=float)
    if not np.isfinite(result).all():
        raise ValueError('Nonfinite teacher comparison returns.')
    return result


def transfer_teachers(config, env, explore_dir, state, seed, run):
    mp, ap, bp = config.migration_params, config.alternating_params, config.learning_params.base_ppo_params
    steps = max(1, int(mp.demos.num_episodes * bp.episode_length) // int(bp.action_repeat))
    if state is None:
        params, normalizer, report = build_bc_init(config, env, explore_dir, run=run)
        if not mp.get('transfer_bc_normalizer', True):
            normalizer = None
        report.update(demo_env_steps=steps * report.get('num_teachers', 0) * int(bp.action_repeat),
                      initial_bc='original', fresh_transitions=report.get('num_transitions', 0))
        report["normalizer_handoff"] = "bc_demonstrations" if normalizer is not None else "fresh"
        return normalizer, params, report
    teachers = select_archive_teachers(explore_dir, list(config.env_config.reward.optimization.labels),
                                      selection=mp.get('selection', 'nondominated'), max_teachers=0)
    normalizer, initial = state.normalizer_params, state.params.hypernetwork
    networks = _networks(config, env, normalizer)
    demo_env = mo_wrapper(env, episode_length=int(bp.episode_length), action_repeat=int(bp.action_repeat))
    report = dict(num_candidates=len(teachers), gate='better', comparisons=[],
                  demo_env_steps=0, gate_eval_env_steps=0, initialized_from_previous_morlax=True)
    selected = []
    inference = factory.make_hypernetwork_inference_fn(networks)
    for index, teacher in enumerate(teachers):
        step, path, _, preference = teacher
        kwargs = dict(seed=seed + index, episodes=32, length=int(bp.episode_length), repeat=int(bp.action_repeat))
        t = policy_return(demo_env, teacher_demos.load_ppo_teacher_policy(path, deterministic=True), preference, **kwargs)
        m = policy_return(demo_env, inference((normalizer, initial), preference, deterministic=True), preference, **kwargs)
        tu, mu = float(preference @ t), float(preference @ m)
        accept = tu > mu
        report['comparisons'].append(dict(step=int(step), preference=preference.tolist(),
            teacher_returns=t.tolist(), morlax_returns=m.tolist(), teacher_utility=tu,
            morlax_utility=mu, accepted=accept))
        report['gate_eval_env_steps'] += 2 * 32 * (int(bp.episode_length)//int(bp.action_repeat)) * int(bp.action_repeat)
        if accept:
            selected.append(teacher)
    report['selected_checkpoint_steps'] = [int(t[0]) for t in selected]
    report.update(num_teachers=len(selected), skipped=not bool(selected))
    if not selected:
        report['reason'] = 'no_qualifying_teachers'
        return normalizer, initial, report
    specs = [teacher_demos.TeacherSpec(f'teacher-{s}', p, w.tolist()) for s,p,_,w in selected]
    fresh = teacher_demos.collect_all_teachers(
        demo_env, specs, seed=seed, num_episodes=int(mp.demos.num_episodes),
        episode_length=int(bp.episode_length), action_repeat=int(bp.action_repeat),
        min_action_std=float(mp.demos.get('min_action_std', 0.35)),
        max_action_std=float(mp.demos.get('max_action_std', 0.75)),
        max_abs_obs=float(mp.demos.get('max_abs_obs', 1e4)),
        filter_unlocking=bool(mp.demos.get('filter_unlocking', True)),
    )
    if not len(fresh['raw_action']):
        report.update(skipped=True, reason='no_valid_demos',
                      demo_env_steps=steps * len(selected) * int(bp.action_repeat))
        return normalizer, initial, report
    bc_steps = int(ap.get('minimal_later_bc_steps', mp.bc.steps))
    params = bc.pretrain_hypernetwork(
        networks, normalizer, teacher_demos.demo_buffer_to_jax(fresh),
        steps=bc_steps, batch_size=int(mp.bc.batch_size), lr=float(mp.bc.lr),
        seed=seed, run=run, init_params=initial,
        pref_jitter_std=float(mp.bc.get('pref_jitter_std', 0.05)),
    )
    report.update(
        demo_env_steps=steps * len(selected) * int(bp.action_repeat),
        fresh_transitions=len(fresh['raw_action']),
        teacher_preferences=[w.tolist() for _, _, _, w in selected],
        bc_steps=bc_steps, bc_lr=float(mp.bc.lr),
    )
    return normalizer, params, report
