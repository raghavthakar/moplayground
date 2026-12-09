"""Offline demonstration buffers for behavioral cloning into MORLAX.

Frozen exploration policies (IntrinsicPPO checkpoints) are rolled out on the
training environment; transitions are tagged with a fixed preference label
``w_label`` that registers where on the MORLAX simplex that behavior should
live.  The buffer seeds BC-based transfer into the MORLAX hypernetwork.

Checkpoint loading goes through ``brax.training.agents.ppo.checkpoint`` so the
network shape is read from the saved ``ppo_network_config.json`` rather than
guessed here -- there is exactly one source of truth for a checkpoint's shape.
"""

from __future__ import annotations

import functools
from dataclasses import dataclass
from typing import Sequence

import jax
import jax.numpy as jnp
import numpy as np
from brax.training.agents.ppo import checkpoint as ppo_checkpoint
from brax.training.agents.ppo import networks as ppo_networks
from brax.training.checkpoint import get_network
from brax.training.types import PRNGKey


@dataclass(frozen=True)
class TeacherSpec:
    """One frozen teacher and the MORLAX preference it anchors."""

    name: str
    checkpoint: str
    preference: Sequence[float]


def load_ppo_teacher_policy(checkpoint_path: str, deterministic: bool = False):
    """Load a brax PPO teacher as ``policy(obs, key) -> (action, extras)``.

    The network shape comes from the checkpoint's saved config. Collection uses
    the stochastic policy (``deterministic=False``) because BC needs the
    pre-tanh ``raw_action`` that only the stochastic branch emits.
    """
    return ppo_checkpoint.load_policy(checkpoint_path, deterministic=deterministic)


def load_ppo_teacher_network_and_params(checkpoint_path: str):
    """Load PPO networks and params straight from a Brax checkpoint.

    Uses ``ppo.checkpoint.load_config`` / ``load`` and
    ``brax.training.checkpoint.get_network(..., make_ppo_networks)``, the same
    path as ``moplayground.learning.inference``.
    """
    config = ppo_checkpoint.load_config(checkpoint_path)
    params = ppo_checkpoint.load(checkpoint_path)
    ppo_net = get_network(config, ppo_networks.make_ppo_networks)
    return ppo_net, params


def _distribution_min_std(dist) -> float:
    for name in ('min_std', '_min_std'):
        if hasattr(dist, name):
            return float(getattr(dist, name))
    return 1e-3


def _resolve_rollout_shape(
    env,
    num_episodes: int | None,
    episode_length: int | None,
    action_repeat: int,
    num_steps: int | None,
) -> tuple[int, int]:
    """Prefer explicit episode shape; fall back to ``num_steps`` for old callers."""
    action_repeat = max(int(action_repeat), 1)
    if num_episodes is None:
        if num_steps is None:
            raise ValueError(
                'collect_teacher_demos requires num_episodes and episode_length, '
                'or num_steps.'
            )
        if episode_length is None:
            episode_length = getattr(env, 'episode_length', None)
        if episode_length is None:
            return 1, int(num_steps)
        episode_length = int(episode_length)
        step_count = max(episode_length // action_repeat, 1)
        num_episodes = max(1, int(np.ceil(int(num_steps) / step_count)))
        return num_episodes, episode_length
    if episode_length is None:
        episode_length = getattr(env, 'episode_length', None)
    if episode_length is None:
        raise ValueError('episode_length is required when num_episodes is set.')
    return int(num_episodes), int(episode_length)


def _empty_demo(obs_dim: int, act_dim: int, pref: np.ndarray) -> dict[str, np.ndarray]:
    nobj = int(pref.shape[0])
    return {
        'observation_state': np.zeros((0, obs_dim), dtype=np.float32),
        'raw_action': np.zeros((0, act_dim), dtype=np.float32),
        'target_loc': np.zeros((0, act_dim), dtype=np.float32),
        'target_scale': np.zeros((0, act_dim), dtype=np.float32),
        'directive': np.zeros((0, nobj), dtype=np.float32),
    }


def collect_teacher_demos(
    env,
    checkpoint_path: str,
    preference: Sequence[float],
    *,
    num_episodes: int | None = None,
    episode_length: int | None = None,
    action_repeat: int = 1,
    num_steps: int | None = None,
    seed: int = 0,
    min_action_std: float = 0.35,
    max_action_std: float = 0.75,
    max_abs_obs: float = 1e4,
    filter_unlocking: bool = True,
) -> dict[str, np.ndarray]:
    """Vectorized teacher rollouts with the student's clamped action std.

    Resets ``num_episodes`` envs in parallel and unrolls
    ``episode_length // action_repeat`` steps inside a JIT ``lax.scan``.
    The executed pre-tanh action is
    ``u = loc + clip(teacher_std) * noise`` (or ``u = loc`` on the
    deterministic retry), so the demo state distribution matches the
    stochastic scale BC will imitate.

    ``num_steps`` is a fallback for older callers that do not pass
    ``num_episodes`` / ``episode_length``.
    """
    num_episodes, episode_length = _resolve_rollout_shape(
        env, num_episodes, episode_length, action_repeat, num_steps
    )
    unroll_length = max(int(episode_length) // max(int(action_repeat), 1), 1)
    pref = np.asarray(preference, dtype=np.float32)

    ppo_net, params = load_ppo_teacher_network_and_params(checkpoint_path)
    normalizer_params, policy_params = params[0], params[1]
    min_std = _distribution_min_std(ppo_net.parametric_action_distribution)

    probe = env.reset(jax.random.split(jax.random.PRNGKey(seed), 1))
    track_crossed = 'threshold_crossed' in probe.info
    num_objs = int(probe.reward.shape[-1]) if probe.reward.ndim >= 1 else 1

    @functools.partial(jax.jit, static_argnums=(2,))
    def _rollout(reset_key, scan_key, deterministic: bool):
        state = env.reset(jax.random.split(reset_key, num_episodes))
        active0 = jnp.ones((num_episodes,), dtype=jnp.bool_)
        unlocked0 = jnp.zeros((num_episodes, num_objs), dtype=jnp.bool_)

        def step(carry, _):
            state, key, active, ep_unlocked = carry
            key, act_key = jax.random.split(key)
            logits = ppo_net.policy_network.apply(
                normalizer_params, policy_params, state.obs
            )
            t_loc, t_scale_raw = jnp.split(logits, 2, axis=-1)
            t_scale = jax.nn.softplus(t_scale_raw) + min_std
            target_scale = jnp.clip(t_scale, min_action_std, max_action_std)
            if deterministic:
                u_exec = t_loc
            else:
                u_exec = t_loc + target_scale * jax.random.normal(
                    act_key, t_loc.shape
                )
            action = jnp.tanh(u_exec)
            nstate = env.step(state, action)
            obs_state = state.obs['state']
            transition = {
                'observation_state': obs_state,
                'target_loc': t_loc,
                'target_scale': target_scale,
                'active': active,
            }
            new_active = active & (nstate.done == 0)
            if track_crossed:
                crossed = nstate.info['threshold_crossed'].astype(jnp.bool_)
                ep_unlocked = ep_unlocked | (crossed & active[:, None])
            return (nstate, key, new_active, ep_unlocked), transition

        (_, _, _, ep_unlocked), traj = jax.lax.scan(
            step, (state, scan_key, active0, unlocked0), (), length=unroll_length
        )
        return traj, ep_unlocked

    def _run(deterministic: bool):
        key = jax.random.PRNGKey(seed + (1 if deterministic else 0))
        key, reset_key, scan_key = jax.random.split(key, 3)
        traj, ep_unlocked = _rollout(reset_key, scan_key, deterministic)
        traj = {k: np.asarray(v) for k, v in traj.items()}
        return traj, np.asarray(ep_unlocked)

    def _select(traj, keep_ep):
        obs = traj['observation_state']
        loc = traj['target_loc']
        scale = traj['target_scale']
        active = np.asarray(traj['active']).astype(bool)
        keep = active & keep_ep[None, :]
        keep &= np.isfinite(obs).all(axis=-1)
        keep &= np.isfinite(loc).all(axis=-1)
        keep &= np.isfinite(scale).all(axis=-1)
        keep &= np.max(np.abs(obs), axis=-1) <= max_abs_obs
        if not np.any(keep):
            return _empty_demo(int(obs.shape[-1]), int(loc.shape[-1]), pref)
        obs_kept = obs[keep].astype(np.float32)
        loc_kept = loc[keep].astype(np.float32)
        scale_kept = scale[keep].astype(np.float32)
        return {
            'observation_state': obs_kept,
            # ``raw_action`` stays the pre-tanh mean for older BC callers.
            'raw_action': loc_kept,
            'target_loc': loc_kept,
            'target_scale': scale_kept,
            'directive': np.tile(pref, (obs_kept.shape[0], 1)),
        }

    traj, ep_unlocked = _run(False)
    keep_ep = np.ones((num_episodes,), dtype=bool)
    if filter_unlocking and track_crossed:
        keep_ep = np.asarray(ep_unlocked).any(axis=-1)
        if not np.any(keep_ep):
            print(
                '[teacher_demos] Warning: 0 episodes unlocked under stochastic '
                'rollouts. Retrying once with deterministic teacher actions '
                '(u_exec = loc); target_scale is still stored as the BC scale.'
            )
            traj, ep_unlocked = _run(True)
            keep_ep = np.asarray(ep_unlocked).any(axis=-1)
            if not np.any(keep_ep):
                print(
                    '[teacher_demos] Warning: 0 episodes unlocked after the '
                    'deterministic retry. Keeping all finite active transitions.'
                )
                keep_ep = np.ones((num_episodes,), dtype=bool)
    return _select(traj, keep_ep)


def merge_demo_buffers(buffers: Sequence[dict[str, np.ndarray]]) -> dict[str, np.ndarray]:
    if not buffers:
        raise ValueError('No demo buffers to merge.')
    return {
        key: np.concatenate([buf[key] for buf in buffers], axis=0)
        for key in buffers[0]
    }


def save_demo_buffer(path: str, buffer: dict[str, np.ndarray]) -> None:
    np.savez_compressed(path, **buffer)


def load_demo_buffer(path: str) -> dict[str, np.ndarray]:
    with np.load(path) as data:
        return {key: np.asarray(data[key]) for key in data.files}


def demo_buffer_to_jax(buffer: dict[str, np.ndarray]) -> dict[str, jnp.ndarray]:
    out = {
        'observation': {'state': jnp.asarray(buffer['observation_state'])},
        'raw_action': jnp.asarray(buffer['raw_action']),
        'directive': jnp.asarray(buffer['directive']),
    }
    if 'target_loc' in buffer:
        out['target_loc'] = jnp.asarray(buffer['target_loc'])
    if 'target_scale' in buffer:
        out['target_scale'] = jnp.asarray(buffer['target_scale'])
    return out


def sample_bc_batch(
    key: PRNGKey,
    buffer: dict[str, jnp.ndarray],
    batch_size: int,
) -> dict[str, jnp.ndarray]:
    """Uniformly sample a BC minibatch from a loaded demo buffer."""
    n = buffer['raw_action'].shape[0]
    idx = jax.random.randint(key, (batch_size,), 0, n)
    batch = {
        'observation': {'state': buffer['observation']['state'][idx]},
        'raw_action': buffer['raw_action'][idx],
        'directive': buffer['directive'][idx],
    }
    if 'target_loc' in buffer:
        batch['target_loc'] = buffer['target_loc'][idx]
    if 'target_scale' in buffer:
        batch['target_scale'] = buffer['target_scale'][idx]
    return batch


def collect_all_teachers(
    env,
    teachers: Sequence[TeacherSpec],
    *,
    num_episodes: int | None = None,
    episode_length: int | None = None,
    action_repeat: int = 1,
    num_steps: int | None = None,
    seed: int = 0,
    min_action_std: float = 0.35,
    max_action_std: float = 0.75,
    max_abs_obs: float = 1e4,
    filter_unlocking: bool = True,
) -> dict[str, np.ndarray]:
    """Collect and merge teacher demos. ``num_steps`` remains a fallback."""
    buffers = []
    for i, teacher in enumerate(teachers):
        print(
            f'Collecting demos for teacher {teacher.name!r} '
            f'at w={list(teacher.preference)} from {teacher.checkpoint}'
        )
        buf = collect_teacher_demos(
            env,
            teacher.checkpoint,
            teacher.preference,
            num_episodes=num_episodes,
            episode_length=episode_length,
            action_repeat=action_repeat,
            num_steps=num_steps,
            seed=seed + i,
            min_action_std=min_action_std,
            max_action_std=max_action_std,
            max_abs_obs=max_abs_obs,
            filter_unlocking=filter_unlocking,
        )
        print(f'  -> {buf["observation_state"].shape[0]} transitions')
        buffers.append(buf)
    merged = merge_demo_buffers(buffers)
    print(f'Merged demo buffer: {merged["observation_state"].shape[0]} transitions')
    return merged
