from brax.envs.base import Env, State, Wrapper
from brax.envs.wrappers.training import EvalMetrics
import jax
from jax import numpy as jnp

class MultiObjectiveEpisodeWrapper(Wrapper):
    """Maintains episode step count and sets done at episode end."""

    def __init__(self, env: Env, episode_length: int, action_repeat: int):
        super().__init__(env)
        self.episode_length = episode_length
        self.action_repeat = action_repeat

    def reset(self, rng: jax.Array) -> State:
        state = self.env.reset(rng)
        state.info['steps'] = jnp.zeros(rng.shape[:-1])
        state.info['truncation'] = jnp.zeros(rng.shape[:-1])
        # Keep separate record of episode done as state.info['done'] can be erased
        # by AutoResetWrapper
        state.info['episode_done'] = jnp.zeros(rng.shape[:-1])
        episode_metrics = dict()
        episode_metrics['sum_reward'] = jnp.zeros_like(state.reward)
        episode_metrics['length'] = jnp.zeros(rng.shape[:-1])
        for metric_name in state.metrics.keys():
            episode_metrics[metric_name] = jnp.zeros(rng.shape[:-1])
        state.info['episode_metrics'] = episode_metrics
        return state

    def step(self, state: State, action: jax.Array) -> State:
        def f(state, _):
            nstate = self.env.step(state, action)
            return nstate, nstate.reward

        state, rewards = jax.lax.scan(f, state, (), self.action_repeat)
        state = state.replace(reward=jnp.sum(rewards, axis=0))
        steps = state.info['steps'] + self.action_repeat
        one = jnp.ones_like(state.done)
        zero = jnp.zeros_like(state.done)
        episode_length = jnp.array(self.episode_length, dtype=jnp.int32)
        done = jnp.where(steps >= episode_length, one, state.done)
        state.info['truncation'] = jnp.where(
            steps >= episode_length, 1 - state.done, zero
        )
        state.info['steps'] = steps

        # Aggregate state metrics into episode metrics
        prev_done = state.info['episode_done']
        state.info['episode_metrics']['sum_reward'] += jnp.sum(rewards, axis=0)
        state.info['episode_metrics']['sum_reward'] *= (1 - prev_done[:, jnp.newaxis])
        state.info['episode_metrics']['length'] += self.action_repeat
        state.info['episode_metrics']['length'] *= (1 - prev_done)
        for metric_name in state.metrics.keys():
            if metric_name != 'reward':
                state.info['episode_metrics'][metric_name] += state.metrics[metric_name]
                state.info['episode_metrics'][metric_name] *= (1 - prev_done)
        state.info['episode_done'] = done
        return state.replace(done=done)
    
class EpisodicThresholdWrapper(Wrapper):
    """Sparsify each objective by an episodic-return threshold.

    Wraps a ``MultiObjectiveEpisodeWrapper`` and gates the per-step reward of
    each objective by whether that objective's *running episodic return* has
    crossed its threshold. Below threshold the objective emits ``0`` (a flat
    zero-return plateau that NSGA-II / Pareto selection cannot rank); once the
    running return reaches the threshold the true per-step reward flows, so the
    per-step reward scale is preserved (no terminal reward spike).

    Relies on the wrapped episode wrapper maintaining the per-objective running
    sum in ``info['episode_metrics']['sum_reward']`` (reset each episode).

    Args:
        env: The wrapped env (must expose ``episode_metrics.sum_reward``).
        thresholds: Per-objective thresholds, length == reward dimension,
            ordered to match ``reward.optimization.objectives``.
    """

    def __init__(self, env: Env, thresholds):
        super().__init__(env)
        self.thresholds = jnp.asarray(thresholds, dtype=jnp.float32)

    def reset(self, rng: jax.Array) -> State:
        state = self.env.reset(rng)
        state.info['threshold_crossed'] = jnp.zeros_like(
            state.reward, dtype=jnp.bool_
        )
        # Zero the ungated step-0 reset reward so it never leaks into returns.
        return state.replace(reward=jnp.zeros_like(state.reward))

    def step(self, state: State, action: jax.Array) -> State:
        prev_crossed = state.info.get(
            'threshold_crossed',
            jnp.zeros_like(state.reward, dtype=jnp.bool_),
        )
        prev_done = state.info['episode_done']
        # Episode boundaries always clear the latch.
        prev_crossed = jnp.where(
            prev_done[:, jnp.newaxis] > 0, False, prev_crossed
        )
        nstate = self.env.step(state, action)
        running = nstate.info['episode_metrics']['sum_reward']
        # Latch crossings so negative per-step rewards cannot re-close the gate.
        crossed = prev_crossed | (running >= self.thresholds)
        nstate.info['threshold_crossed'] = crossed
        gate = crossed.astype(nstate.reward.dtype)
        return nstate.replace(reward=nstate.reward * gate)


class MultiObjectiveEvalWrapper(Wrapper):
    """Brax env with eval metrics."""

    def reset(self, rng: jax.Array) -> State:
        reset_state = self.env.reset(rng)
        reset_state.metrics['reward'] = reset_state.reward
        episode_metrics = jax.tree_util.tree_map(
            jnp.zeros_like, reset_state.metrics
        )
        # Keep episodic reward accumulator at zeros (exclude step-0 reset).
        episode_metrics['reward'] = jnp.zeros_like(reset_state.reward)
        if 'threshold_crossed' in reset_state.info:
            episode_metrics['threshold_crossed'] = jnp.zeros_like(
                reset_state.reward, dtype=jnp.bool_
            )
        eval_metrics = EvalMetrics(
            episode_metrics=episode_metrics,
            active_episodes=jnp.ones(reset_state.reward.shape[0]),
            episode_steps=jnp.zeros(reset_state.reward.shape[0]),
        )
        reset_state.info['eval_metrics'] = eval_metrics
        return reset_state

    def step(self, state: State, action: jax.Array) -> State:
        state_metrics = state.info['eval_metrics']
        if not isinstance(state_metrics, EvalMetrics):
            raise ValueError(
                f'Incorrect type for state_metrics: {type(state_metrics)}'
            )
        del state.info['eval_metrics']
        nstate = self.env.step(state, action)
        episode_steps = jnp.where(
            state_metrics.active_episodes,
            nstate.info['steps'],
            state_metrics.episode_steps,
        )
        old_reward = state_metrics.episode_metrics['reward'].copy()
        del state_metrics.episode_metrics['reward']
        old_crossed = None
        if 'threshold_crossed' in state_metrics.episode_metrics:
            old_crossed = state_metrics.episode_metrics['threshold_crossed']
            del state_metrics.episode_metrics['threshold_crossed']
        if 'reward' in nstate.metrics:
            del nstate.metrics['reward']
        episode_metrics = jax.tree_util.tree_map(
            lambda a, b: a + b * state_metrics.active_episodes,
            state_metrics.episode_metrics,
            nstate.metrics,
        )
        nstate.metrics['reward'] = nstate.reward
        # Accumulate the current step reward directly (no off-by-one shift).
        episode_metrics['reward'] = (
            old_reward
            + nstate.reward * state_metrics.active_episodes[:, jnp.newaxis]
        )
        if old_crossed is not None and 'threshold_crossed' in nstate.info:
            episode_metrics['threshold_crossed'] = old_crossed | (
                nstate.info['threshold_crossed']
                & (state_metrics.active_episodes[:, jnp.newaxis] > 0)
            )
        active_episodes = state_metrics.active_episodes * (1 - nstate.done)

        eval_metrics = EvalMetrics(
            episode_metrics=episode_metrics,
            active_episodes=active_episodes,
            episode_steps=episode_steps,
        )
        nstate.info['eval_metrics'] = eval_metrics
        return nstate
