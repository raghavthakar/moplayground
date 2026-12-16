"""Behavioral cloning of teacher demos into a MORLAX hypernetwork.

This is the migration bridge: given an offline buffer of (observation,
raw_action, preference) tuples from frozen exploration teachers, train a cold
MORLAX hypernetwork by pure supervised BC so that at each teacher's labeled
preference it emits that teacher's actions. The resulting hypernetwork params
are used, together with the demo-fitted observation normalizer, as
MORLAX's policy init (see morlax.train's ``init_hypernetwork_params``
and ``init_normalizer_params``); MORLAX training itself is untouched.

The BC loss vmaps ``policy_network.apply`` over the hypernetwork's per-preference
batch of policy params -- the hypernet emits one policy per preference in a
batch, so the policy network must be mapped over that leading axis.
"""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
import optax
from brax.training.acme import running_statistics, specs

from moplayground.moppo import acting, factory
from moplayground.moppo.teacher_demos import sample_bc_batch
from moplayground.utils.pareto import compute_pareto_statistics


def build_normalizer(buffer: dict) -> running_statistics.RunningStatisticsState:
    """Frozen observation normalizer estimated from the demo buffer."""
    obs_dim = int(buffer['observation']['state'].shape[-1])
    normalizer = running_statistics.init_state(
        {'state': specs.Array((obs_dim,), jnp.float32)}
    )
    return running_statistics.update(normalizer, buffer['observation'])


def standard_eval_preferences(num_objectives: int) -> list[np.ndarray]:
    """Fixed preference anchors for comparable BC head-start measurement."""
    if num_objectives == 2:
        return [
            np.array([1.0, 0.0], dtype=np.float32),
            np.array([0.0, 1.0], dtype=np.float32),
            np.array([0.5, 0.5], dtype=np.float32),
        ]
    return [np.ones(num_objectives, dtype=np.float32) / num_objectives]


def _unlock_fraction(
    unlocked: np.ndarray | None,
    rewards: np.ndarray,
    thresholds: list[float] | None,
) -> dict:
    """Fraction of evaluated preferences that cross each threshold.

    Prefers latched ``threshold_crossed`` fractions when available; falls back
    to ``rewards > 0.0`` for ungated / legacy eval paths.
    """
    if thresholds is None or len(thresholds) == 0:
        return {}
    thr = np.asarray(thresholds, dtype=float)
    # Prefer explicit unlock flags; otherwise derive from rewards.
    if unlocked is not None:
        flags = np.asarray(unlocked, dtype=bool)
    else:
        # rewards must be (num_preferences, num_objectives); bail out otherwise so a
        # shape surprise degrades to "no unlock stats" instead of crashing the run.
        if rewards.ndim != 2 or rewards.shape[1] < len(thr):
            return {}
        flags = rewards[:, : len(thr)] > 0.0
    if flags.ndim != 2 or flags.shape[1] < len(thr):
        return {}
    out = {}
    flags = flags[:, : len(thr)]
    for i in range(len(thr)):
        out[f'unlock_obj_{i}'] = float(flags[:, i].mean())
    out['unlock_both'] = float(flags.all(axis=1).mean())
    return out


def evaluate_hypernetwork(
    networks: factory.MORLAXNetworks,
    normalizer: running_statistics.RunningStatisticsState,
    hypernet_params,
    env,
    preferences: list,
    *,
    episode_length: int,
    action_repeat: int,
    seed: int = 0,
    thresholds: list[float] | None = None,
    teacher_objectives: list[np.ndarray] | None = None,
    num_eval_envs: int = 64,
    ref_point_max: list[float] | None = None,
) -> dict:
    """Roll out a hypernetwork at fixed preferences; return summary metrics.

    Each preference is rolled out in ``num_eval_envs`` parallel envs and the
    per-objective episodic returns are averaged, giving one ``(num_objectives,)``
    return vector per preference. Uses the same gated training env as MORLAX so
    BC numbers are comparable to finetune step-0 ``eval/hypervolume``.
    """
    from moplayground.learning.wrappers import MultiObjectiveEvalWrapper

    inference_fn = factory.make_hypernetwork_inference_fn(networks)
    params = (normalizer, hypernet_params)
    prefs = [np.asarray(p, dtype=np.float32) for p in preferences]
    eval_env = MultiObjectiveEvalWrapper(env)
    unroll_len = episode_length // action_repeat

    # Probe once (outside jit) so the compiled rollout has a fixed return type.
    _probe = eval_env.reset(jax.random.split(jax.random.PRNGKey(seed), num_eval_envs))
    _track_crossed = 'threshold_crossed' in _probe.info['eval_metrics'].episode_metrics

    @jax.jit
    def rollout(pref, key):
        directive = jnp.asarray(pref, dtype=jnp.float32)
        policy = inference_fn(params, directive, deterministic=True)
        state = eval_env.reset(jax.random.split(key, num_eval_envs))
        final_state = acting.generate_unroll(
            eval_env, state, policy, directive, key, unroll_length=unroll_len
        )[0]
        # episode_metrics['reward'] is (num_eval_envs, num_objectives); average
        # the parallel rollouts into one return vector for this preference.
        em = final_state.info['eval_metrics'].episode_metrics
        episodic_return = jnp.mean(em['reward'], axis=0)
        if _track_crossed:
            crossed = jnp.mean(
                em['threshold_crossed'].astype(jnp.float32), axis=0
            )
            return episodic_return, crossed
        return episodic_return, jnp.zeros_like(episodic_return)

    key = jax.random.PRNGKey(seed)
    rewards = []
    crossed_fracs = []
    for pref in prefs:
        key, sub = jax.random.split(key)
        ret, crossed = rollout(pref, sub)
        rewards.append(np.asarray(ret, dtype=float))
        if _track_crossed:
            crossed_fracs.append(np.asarray(crossed, dtype=float))
    rewards = np.stack(rewards, axis=0).astype(float)  # (num_preferences, num_objectives)
    directives = np.stack(prefs, axis=0).astype(float)
    unlocked = (
        (np.stack(crossed_fracs, axis=0) > 0.0)
        if crossed_fracs
        else None
    )

    try:
        stats = compute_pareto_statistics(rewards, ref_point_max=ref_point_max)
        hv = float(stats.hypervolume)
        sparsity = float(stats.sparsity)
    except Exception:
        hv, sparsity = float('nan'), float('nan')

    report = {
        'hypervolume': hv,
        'sparsity': sparsity,
        'num_points': int(len(prefs)),
        'forward_max': float(rewards[:, 0].max()) if rewards.shape[1] >= 1 else float('nan'),
        'jump_max': float(rewards[:, 1].max()) if rewards.shape[1] >= 2 else float('nan'),
        'rewards': rewards.tolist(),
        'directives': directives.tolist(),
        **_unlock_fraction(unlocked, rewards, thresholds),
    }

    if teacher_objectives is not None:
        retention = []
        for i, (pref, t_obj) in enumerate(zip(prefs, teacher_objectives)):
            student = rewards[i]
            teacher = np.asarray(t_obj, dtype=float)
            retention.append({
                'preference': pref.tolist(),
                'teacher_objectives': teacher.tolist(),
                'student_returns': student.tolist(),
                'ratio': (student / np.maximum(teacher, 1e-6)).tolist(),
            })
        report['teacher_retention'] = retention
    return report


def _log_eval_report(run, prefix: str, report: dict, step: int = 0):
    """Log a compact scalar view of ``evaluate_hypernetwork`` to W&B."""
    if run is None:
        return
    metrics = {
        f'{prefix}/hypervolume': report['hypervolume'],
        f'{prefix}/sparsity': report.get('sparsity', float('nan')),
        f'{prefix}/forward_max': report['forward_max'],
        f'{prefix}/jump_max': report['jump_max'],
        f'{prefix}/num_points': report['num_points'],
    }
    for key, val in report.items():
        if key.startswith('unlock_'):
            metrics[f'{prefix}/{key}'] = val
    run.log(metrics, step=step)


def _perturb_directive(directive, key, std: float):
    """Gaussian simplex smoothing: clip to >= 1e-4 and renormalize."""
    eps = std * jax.random.normal(key, directive.shape)
    directive = jnp.clip(directive + eps, 1e-4)
    return directive / jnp.sum(directive, axis=-1, keepdims=True)


def _with_directive(batch, directive):
    out = {
        'observation': batch['observation'],
        'raw_action': batch['raw_action'],
        'directive': directive,
    }
    if 'target_loc' in batch:
        out['target_loc'] = batch['target_loc']
    if 'target_scale' in batch:
        out['target_scale'] = batch['target_scale']
    return out


def pretrain_hypernetwork(
    networks: factory.MORLAXNetworks,
    normalizer: running_statistics.RunningStatisticsState,
    buffer: dict,
    *,
    steps: int,
    batch_size: int,
    lr: float,
    seed: int = 0,
    log_every: int = 1000,
    pref_jitter_std: float = 0.05,
    run=None,
    init_params=None,
):
    """Distill teacher demos into a MORLAX hypernetwork; return its params.

    When ``buffer`` carries ``target_loc`` / ``target_scale``, the loss is the
    analytical Gaussian KL ``KL(N(loc_T, scale_T^2) || N(loc_S, scale_S^2))``.
    Otherwise it falls back to NLL on ``raw_action``. ``pref_jitter_std > 0``
    perturbs the preference label on the simplex before the hypernetwork.
    """
    hyper = networks.hypernetwork
    policy_apply = jax.vmap(networks.policy_network.apply, in_axes=(None, 0, 0))
    parametric_action_distribution = networks.parametric_action_distribution
    use_kl = 'target_loc' in buffer and 'target_scale' in buffer

    def bc_loss(params, batch):
        policy_params, _ = hyper.apply(params, batch['directive'])
        logits = policy_apply(normalizer, policy_params, batch['observation'])
        if use_kl:
            s_loc, s_scale_raw = jnp.split(logits, 2, axis=-1)
            s_scale = jax.nn.softplus(s_scale_raw) + 1e-3
            t_loc = batch['target_loc']
            t_scale = batch['target_scale']
            kl = (
                jnp.log(s_scale / t_scale)
                + (jnp.square(t_scale) + jnp.square(t_loc - s_loc))
                / (2.0 * jnp.square(s_scale))
                - 0.5
            )
            loss = jnp.mean(kl)
            metrics = {
                'bc/loss': loss,
                'bc/mean_mse': jnp.mean(jnp.square(s_loc - t_loc)),
                'bc/student_std_mean': jnp.mean(s_scale),
            }
            return loss, metrics
        log_prob = parametric_action_distribution.log_prob(
            logits, batch['raw_action']
        )
        loss = -jnp.mean(log_prob)
        return loss, {'bc/loss': loss}

    params = hyper.init(jax.random.PRNGKey(seed)) if init_params is None else init_params
    optimizer = optax.adam(lr)
    opt_state = optimizer.init(params)

    @jax.jit
    def train_step(params, opt_state, key):
        key, sample_key, jitter_key = jax.random.split(key, 3)
        batch = sample_bc_batch(sample_key, buffer, batch_size)
        if pref_jitter_std > 0.0:
            directive = _perturb_directive(
                batch['directive'], jitter_key, pref_jitter_std
            )
            batch = _with_directive(batch, directive)
        (loss, metrics), grads = jax.value_and_grad(bc_loss, has_aux=True)(
            params, batch
        )
        updates, opt_state = optimizer.update(grads, opt_state)
        params = optax.apply_updates(params, updates)
        return params, opt_state, metrics

    key = jax.random.PRNGKey(seed)
    for step in range(1, steps + 1):
        key, sub = jax.random.split(key)
        params, opt_state, metrics = train_step(params, opt_state, sub)
        if step == 1 or step % log_every == 0 or step == steps:
            metrics_f = {name: float(value) for name, value in metrics.items()}
            extra = ''
            if 'bc/mean_mse' in metrics_f:
                extra = (
                    f' mse={metrics_f["bc/mean_mse"]:.4f}'
                    f' std={metrics_f["bc/student_std_mean"]:.4f}'
                )
            print(
                f'  [bc {step}/{steps}] loss={metrics_f["bc/loss"]:.4f}{extra}'
            )
            if run is not None:
                run.log(metrics_f, step=step)
    return params
