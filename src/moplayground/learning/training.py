from pathlib import Path
import time
import yaml
import os
import datetime
import pandas as pd
from datetime import datetime
from zoneinfo import ZoneInfo

# RL imports
import functools
from brax.training.agents.ppo import checkpoint

import moplayground as mop
from moplayground.moppo import morlax
from moplayground.moppo import amor
from moplayground.moppo import intrinsic_ppo
from moplayground.moppo import factory
from moplayground.learning.wrappers import MultiObjectiveEpisodeWrapper
from moplayground.learning.wrappers import EpisodicThresholdWrapper
from brax.envs.wrappers.training import VmapWrapper
from brax.training.agents.ppo import networks as ppo_networks

# jax and MJX imports
from mujoco_playground import wrapper
from mujoco_playground._src import mjx_env
import minimal_mjx as mm

def setup_morlax(config):
    general_ppo_params = config.learning_params.base_ppo_params
    morlax_algo_params = config.learning_params.morlax_params.train_fn_params
    network_params = config.learning_params.morlax_params.network_params
    
    train_fn_params = dict(general_ppo_params) | dict(morlax_algo_params)

    network_factory = functools.partial(
        factory.make_morlax_networks,
        **network_params
    )

    train_fn = functools.partial(
        morlax.train, **dict(train_fn_params),
        network_factory=network_factory,
    )
        
    return train_fn, network_factory

def setup_amor(config):
    general_ppo_params = config.learning_params.base_ppo_params
    amor_algo_params   = config.learning_params.amor_params.train_fn_params
    network_params     = config.learning_params.amor_params.network_params

    train_fn_params = dict(general_ppo_params) | dict(amor_algo_params)

    network_factory = functools.partial(
        factory.make_amor_networks,
        **network_params
    )

    train_fn = functools.partial(
        amor.train, **dict(train_fn_params),
        network_factory=network_factory,
    )

    return train_fn, network_factory


def setup_intrinsic_ppo(config):
    """Stage-1 explorer: PPO on RND novelty; extrinsic eval for unlocks."""
    general_ppo_params = dict(config.learning_params.base_ppo_params)
    ip_cfg = config.learning_params.intrinsic_ppo_params
    train_overrides = dict(ip_cfg.get('train_fn_params', {}))
    network_params = dict(ip_cfg.get('network_params', {}))
    rnd_params = dict(ip_cfg.get('rnd_params', {}))

    # Unlock thresholds: prefer explicit intrinsic config, else env sparse gate.
    unlock = train_overrides.pop('unlock_thresholds', None)
    if unlock is None:
        thr_cfg = config.env_config.reward.get('episodic_threshold', None)
        if thr_cfg is not None and thr_cfg.get('enabled', False):
            unlock = list(thr_cfg.thresholds)

    train_fn_params = general_ppo_params | train_overrides
    train_fn_params['unlock_thresholds'] = unlock
    # Map rnd_* keys expected by intrinsic_ppo.train
    if 'hidden_layer_sizes' in rnd_params:
        train_fn_params['rnd_hidden_layer_sizes'] = rnd_params['hidden_layer_sizes']
    if 'output_size' in rnd_params:
        train_fn_params['rnd_output_size'] = rnd_params['output_size']
    if 'learning_rate' in rnd_params:
        train_fn_params['rnd_learning_rate'] = rnd_params['learning_rate']
    if 'scale' in rnd_params:
        train_fn_params['rnd_reward_scale'] = rnd_params['scale']

    network_factory = functools.partial(
        ppo_networks.make_ppo_networks,
        **network_params,
    )
    train_fn = functools.partial(
        intrinsic_ppo.train,
        **train_fn_params,
        network_factory=network_factory,
    )
    return train_fn, network_factory


_ALGO_HANDLERS = {
    'morlax': setup_morlax,
    'amor':   setup_amor,
    'intrinsic_ppo': setup_intrinsic_ppo,
}


def _get_commit_hash(warn=False):
    """Return HEAD hash without blocking on ``input()`` (Slurm-safe).

    The installed ``minimal_mjx.utils.config.get_commit_hash`` prompts via
    ``input()`` when the tree is dirty and does not accept ``warn=``.
    """
    import subprocess

    try:
        commit_hash = subprocess.check_output(
            ['git', 'rev-parse', 'HEAD'], text=True
        ).strip()
        status = subprocess.check_output(
            ['git', 'status', '--porcelain'], text=True
        ).strip()
        if status:
            msg = (
                'Warning: unadded or uncommitted changes in the repository.'
            )
            if warn:
                input(f'{msg} Press ENTER to continue...')
            else:
                print(msg)
        return commit_hash
    except subprocess.CalledProcessError as e:
        print(f'Error getting commit hash: {e}')
        return None


def create_training_directory(config, warn_github_changes=True):
    output_dir = Path(config['save_dir']) / config['name']
    os.makedirs(output_dir, exist_ok=True)

    config_save_path = Path(output_dir) / 'config.yaml'
    if config.name != 'test':
        config.git_hash = _get_commit_hash(warn=warn_github_changes)
    with open(config_save_path, 'w') as f:
        yaml.dump(config.to_dict(), f)

    return output_dir


def train_policy(
    config,
    env,
    eval_env,
    run=None,
    handle_params=None,
    warn_github_changes=False,
    progress_fn=None,
    log_step_offset=0,
    steps_out=None,
):
    """Train a policy on the given environment.

    Sets up the GPU, builds MOPPO network parameters from ``config``, saves
    the resolved config alongside the run, and dispatches to either the
    standard single-objective trainer (when ``config.mo2so.enabled`` is
    True — wrapping ``env``/``eval_env`` with ``Multi2SingleObjective``)
    or the multi-objective ``mo_train`` loop.

    Args:
        config: Training config (ConfigDict). Must include ``save_dir``,
            ``name``, ``mo2so`` (with ``enabled`` and, if enabled,
            ``weighting``), and ``learning_params``.
        env: Training environment.
        eval_env: Evaluation environment used for periodic rollouts.
        run: (optional) Experiment-tracking handle (e.g. a wandb run) forwarded to the
            multi-objective trainer; ignored on the single-objective path.
        handle_params: (optional) Callable ``config -> (train_fn, network_factory)``.
            Defaults to the handler registered for ``config.algorithm`` in
            ``_ALGO_HANDLERS``.
        warn_github_changes: (optional) If True, warn about uncommitted git
            changes when creating the training directory. Defaults to False.
        progress_fn: (optional) Callback invoked each eval step as
            ``progress_fn(run, num_steps, metrics, save_dir, training_data)``
            to log/plot training progress. Defaults to
            ``mop.utils.plotting.plot_mo_progress``.
        log_step_offset: Added only to the step forwarded to ``progress_fn``
            (W&B and local progress plots). Archive checkpoints stay on the
            phase-local env step so they still match the files the trainer
            just wrote. Migration finetune passes the explore env-step count
            so comparison charts share a total-frames axis with the baseline.
        steps_out: (optional) List that receives each phase-local env step
            passed into the progress callback, before ``log_step_offset``.

    Returns:
        Tuple ``(make_inference_fn, params)`` — a factory that builds an
        inference function and the trained policy parameters.
    """
    if progress_fn is None:
        progress_fn = mop.utils.plotting.plot_mo_progress
    mm.utils.setupGPU.run_setup()
    config = mm.utils.config.create_config_dict(config)
    output_dir = create_training_directory(config, warn_github_changes=warn_github_changes)

    # Load training and network structure
    if handle_params is None:
        print('Using default parameter handler')
        algo = config.algorithm
        if algo not in _ALGO_HANDLERS:
            raise ValueError(
                f"Unknown algorithm '{algo}'. Expected one of {list(_ALGO_HANDLERS)}."
            )
        handle_params = _ALGO_HANDLERS[algo]
    train_fn, network_factory = handle_params(config)

    network_config = checkpoint.network_config(
        observation_size=eval_env.observation_size,
        action_size=eval_env.action_size,
        normalize_observations=config.learning_params.base_ppo_params.normalize_observations,
        network_factory=network_factory,
    )
    opt = env.params.reward.optimization
    # Prefer human-readable labels when present; fall back to objective ids.
    from moplayground.moppo.archive import ExtrinsicArchive

    plot_labels = (
        list(opt.labels)
        if hasattr(opt, 'labels') and opt.labels is not None
        else list(opt.objectives)
    )
    thr_cfg = config.env_config.reward.get('episodic_threshold', None)
    thresholds = None
    if thr_cfg is not None and thr_cfg.get('enabled', False):
        thresholds = list(thr_cfg.thresholds)
    # Optional maximization-space HV reference. Absent => origin (legacy).
    # Prefer a dense-calibrated nadir margin when objectives can be negative
    # (walker energy, ant velocity), else origin HV zeros those points.
    hv_ref = config.get('hv_ref_point_max', None)
    if hv_ref is not None:
        hv_ref = [float(x) for x in hv_ref]
        print(f'[train] HV ref_point_max={hv_ref}')
    training_data = mop.utils.plotting.MOTrainingPlottingInfo(
        start_time = time.time(),
        labels = plot_labels,
        thresholds = list(thresholds) if thresholds is not None else [],
        hv_ref_point_max = hv_ref,
    )
    archive = (
        ExtrinsicArchive(
            thresholds, output_dir, plot_labels, hv_ref_point_max=hv_ref,
        )
        if thresholds is not None
        else None
    )

    def _progress(num_steps, metrics):
        phase_step = int(num_steps)
        if steps_out is not None:
            steps_out.append(phase_step)
        if archive is not None and 'reward' in metrics:
            n_new = archive.ingest(
                num_steps,
                metrics['reward'],
                unlocked=metrics.get('threshold_crossed', None),
            )
            archive.annotate(metrics)
            archive.save_csv(output_dir / 'archive.csv')
            archive.attach_checkpoint(
                num_steps, output_dir / f'{phase_step:012d}'
            )
            if n_new:
                print(
                    f'Archive: +{n_new} at step {phase_step} '
                    f'(size={archive.size}, hv={metrics.get("archive/hypervolume")})'
                )
        progress_fn(
            run             = run,
            num_steps       = phase_step + int(log_step_offset),
            metrics         = metrics,
            save_dir        = output_dir,
            training_data   = training_data
        )

    def _save_policy(current_step, make_policy, params):
        mm.utils.logging.save_model(
            current_step,
            make_policy,
            params,
            network_config,
            output_dir=output_dir,
            run=run,
        )
        if archive is not None:
            archive.attach_checkpoint(
                current_step, output_dir / f'{int(current_step):012d}'
            )

    train_fn = functools.partial(
        train_fn,
        progress_fn=_progress,
        policy_params_fn=_save_policy,
    )
    
    # Start training
    if run:
        run.log_artifact(str(output_dir / 'config.yaml'), name='config')
    print(
        'Started training at', 
        datetime.now(ZoneInfo("America/New_York")).strftime("%Y-%m-%d %H:%M:%S %Z")
    )
    make_inference_fn, trained_params, metrics = train_fn(
        environment=env,
        wrap_env_fn=mo_wrapper,
        eval_env=eval_env
    )
    
    return make_inference_fn, trained_params, metrics    

def mo_wrapper(
    env: mjx_env.MjxEnv,
    episode_length: int = 1000,
    action_repeat: int = 1,
    randomization_fn = None,
) -> wrapper.Wrapper:
    """Multi-Objective Wrapper"""

    # Optional episodic-return sparsification, read from the (unwrapped) env's
    # config. Absent/disabled => identical to the dense pipeline.
    thresholds = None
    reward_cfg = getattr(getattr(env, 'params', None), 'reward', None)
    if reward_cfg is not None and 'episodic_threshold' in reward_cfg:
        threshold_cfg = reward_cfg.episodic_threshold
        if threshold_cfg.get('enabled', False):
            thresholds = list(threshold_cfg.thresholds)

    env = VmapWrapper(env)
    env = MultiObjectiveEpisodeWrapper(env, episode_length, action_repeat)
    if thresholds is not None:
        env = EpisodicThresholdWrapper(env, thresholds)
    env = wrapper.BraxAutoResetWrapper(env)
    return env
