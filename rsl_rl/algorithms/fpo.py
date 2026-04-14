# Copyright (c) 2021-2025, ETH Zurich and NVIDIA CORPORATION
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

from __future__ import annotations

import torch
import torch.nn as nn
import torch.optim as optim
from copy import deepcopy
from itertools import chain

from rsl_rl.modules import FlowActorCritic
from rsl_rl.modules.rnd import RandomNetworkDistillation
from rsl_rl.storage import RolloutStorage
from rsl_rl.utils import string_to_callable


class FPO:
    """Flow Policy Optimization algorithm (https://arxiv.org/abs/2507.21053).

    This implementation supports both the vanilla FPO algorithm and the FPO++ variant
    from "Flow Policy Gradients for Robot Control" (https://arxiv.org/abs/2602.02481).

    **Vanilla FPO** (default):
        per_sample_ratio=False, use_aspo=False
        One ratio per action (average CFM losses over MC samples, then exp).
        Standard PPO clipping for both positive and negative advantages.

    **FPO++**:
        per_sample_ratio=True, use_aspo=True
        Per-sample ratios with independent clipping per MC sample.
        Asymmetric trust region: PPO clipping for A>=0, SPO for A<0.

    Key ablation parameters:
        * ``cfm_loss_mode`` – ``"u"`` (plain velocity MSE) vs ``"u_but_supervise_as_eps"``
          (tau^2-weighted velocity MSE).
        * ``cfm_action_reduction`` – ``"sum"`` vs ``"mean"`` over action dim.
        * ``discretize_timesteps`` – match training timesteps to the ODE integration grid.
        * ``store_mc_samples`` – fix MC noise at rollout time vs re-sample each mini-batch.
        * ``exponent_clip`` – clamp the exponent before ``exp()`` for stability.
        * ``inner_clamp`` – per-sample clamp on CFM loss differences before averaging.
        * ``per_sample_ratio`` – FPO++ per-sample ratios (vs per-action).
        * ``use_aspo`` – FPO++ asymmetric trust region.
        * ``clip_actions`` – clamp ODE outputs before storing in rollout buffer.
        * ``reward_scaling`` – multiplicative reward scaling before GAE.

    See the config docstrings for detailed explanations of each parameter.
    """

    policy: FlowActorCritic
    """The actor critic module."""

    def __init__(
        self,
        policy,
        num_learning_epochs=5,
        num_mini_batches=4,
        clip_param=0.2,
        gamma=0.99,
        lam=0.95,
        value_loss_coef=1.0,
        learning_rate=0.001,
        max_grad_norm=1.0,
        use_clipped_value_loss=True,
        schedule="adaptive",
        sigma_min=0.00001,
        num_mc_samples=16,
        device="cpu",
        normalize_advantage_per_mini_batch=False,
        # CNN parameters
        share_cnn_encoders=False,
        # --- Ablation parameters ---
        cfm_loss_mode="u",
        discretize_timesteps=False,
        store_mc_samples=False,
        cfm_action_reduction="sum",
        exponent_clip=None,
        reward_scaling=1.0,
        clip_actions=None,
        inner_clamp=None,
        # --- FPO++ parameters (arxiv 2602.02481) ---
        per_sample_ratio=False,
        use_aspo=False,
        # --- Optimizer parameters ---
        use_adamw=False,
        weight_decay=None,
        adam_betas=None,
        lr_decay_total_iters=None,
        # RND parameters
        rnd_cfg: dict | None = None,
        # Symmetry parameters
        symmetry_cfg: dict | None = None,
        # Distributed training parameters
        multi_gpu_cfg: dict | None = None,
    ):
        # device-related parameters
        self.device = device
        self.is_multi_gpu = multi_gpu_cfg is not None
        # Multi-GPU parameters
        if multi_gpu_cfg is not None:
            self.gpu_global_rank = multi_gpu_cfg["global_rank"]
            self.gpu_world_size = multi_gpu_cfg["world_size"]
        else:
            self.gpu_global_rank = 0
            self.gpu_world_size = 1

        # RND components
        if rnd_cfg is not None:
            # Extract parameters used in ppo
            rnd_lr = rnd_cfg.pop("learning_rate", 1e-3)
            # Create RND module
            self.rnd = RandomNetworkDistillation(device=self.device, **rnd_cfg)
            # Create RND optimizer
            params = self.rnd.predictor.parameters()
            self.rnd_optimizer = optim.Adam(params, lr=rnd_lr)
        else:
            self.rnd = None
            self.rnd_optimizer = None

        # Symmetry components
        if symmetry_cfg is not None:
            # Check if symmetry is enabled
            use_symmetry = symmetry_cfg["use_data_augmentation"] or symmetry_cfg["use_mirror_loss"]
            # Print that we are not using symmetry
            if not use_symmetry:
                print("Symmetry not used for learning. We will use it for logging instead.")
            # If function is a string then resolve it to a function
            if isinstance(symmetry_cfg["data_augmentation_func"], str):
                symmetry_cfg["data_augmentation_func"] = string_to_callable(symmetry_cfg["data_augmentation_func"])
            # Check valid configuration
            if symmetry_cfg["use_data_augmentation"] and not callable(symmetry_cfg["data_augmentation_func"]):
                raise ValueError(
                    "Data augmentation enabled but the function is not callable:"
                    f" {symmetry_cfg['data_augmentation_func']}"
                )
            # Store symmetry configuration
            self.symmetry = symmetry_cfg
        else:
            self.symmetry = None

        # Policy and optimizer
        self.policy = policy
        self.policy.to(self.device)
        if use_adamw:
            if weight_decay is None:
                raise ValueError("weight_decay must be set when use_adamw=True")
            adamw_kwargs = {"lr": learning_rate, "weight_decay": weight_decay}
            if adam_betas is not None:
                adamw_kwargs["betas"] = tuple(adam_betas)
            self.optimizer = optim.AdamW(self.policy.parameters(), **adamw_kwargs)
        else:
            adam_kwargs = {"lr": learning_rate}
            if adam_betas is not None:
                adam_kwargs["betas"] = tuple(adam_betas)
            self.optimizer = optim.Adam(self.policy.parameters(), **adam_kwargs)

        # LR scheduler (Fix 4 Option B)
        if schedule in ("cosine", "linear"):
            if lr_decay_total_iters is None:
                raise ValueError(
                    f"lr_decay_total_iters must be set when schedule='{schedule}'. "
                    "Set it to the total number of training iterations (e.g. max_iterations)."
                )
            if schedule == "cosine":
                self.lr_scheduler = optim.lr_scheduler.CosineAnnealingLR(
                    self.optimizer, T_max=lr_decay_total_iters, eta_min=0
                )
            else:  # "linear"
                self.lr_scheduler = optim.lr_scheduler.LinearLR(
                    self.optimizer, start_factor=1.0, end_factor=0.0, total_iters=lr_decay_total_iters
                )
        else:
            self.lr_scheduler = None

        # Create rollout storage
        self.storage: RolloutStorage = None  # type: ignore
        self.transition = RolloutStorage.Transition()

        # PPO-like parameters
        self.clip_param = clip_param
        self.num_learning_epochs = num_learning_epochs
        self.num_mini_batches = num_mini_batches
        self.value_loss_coef = value_loss_coef
        self.gamma = gamma
        self.lam = lam
        self.max_grad_norm = max_grad_norm
        self.use_clipped_value_loss = use_clipped_value_loss
        self.sigma_min = sigma_min
        self.num_mc_samples = num_mc_samples
        self.schedule = schedule
        self.learning_rate = learning_rate
        self.normalize_advantage_per_mini_batch = normalize_advantage_per_mini_batch

        # --- Ablation parameters ---
        assert cfm_loss_mode in ("u", "u_but_supervise_as_eps"), (
            f"Unknown cfm_loss_mode '{cfm_loss_mode}'. Must be 'u' or 'u_but_supervise_as_eps'."
        )
        self.cfm_loss_mode = cfm_loss_mode

        self.discretize_timesteps = discretize_timesteps

        self.store_mc_samples = store_mc_samples

        assert cfm_action_reduction in ("sum", "mean"), (
            f"Unknown cfm_action_reduction '{cfm_action_reduction}'. Must be 'sum' or 'mean'."
        )
        self.cfm_action_reduction = cfm_action_reduction

        self.exponent_clip = exponent_clip

        self.reward_scaling = reward_scaling

        self.clip_actions = clip_actions
        self.inner_clamp = inner_clamp

        # FPO++ parameters
        self.per_sample_ratio = per_sample_ratio
        self.use_aspo = use_aspo

        # Print ablation config for clarity
        print("[FPO] Ablation config:")
        print(f"  cfm_loss_mode          = {self.cfm_loss_mode}")
        print(f"  cfm_action_reduction   = {self.cfm_action_reduction}")
        print(f"  discretize_timesteps   = {self.discretize_timesteps}")
        print(f"  store_mc_samples       = {self.store_mc_samples}")
        print(f"  exponent_clip          = {self.exponent_clip}")
        print(f"  inner_clamp            = {self.inner_clamp}")
        print(f"  reward_scaling         = {self.reward_scaling}")
        print(f"  clip_param             = {self.clip_param}")
        print(f"  value_loss_coef        = {self.value_loss_coef}")
        print(f"  clip_actions           = {self.clip_actions}")
        print(f"  per_sample_ratio       = {self.per_sample_ratio}")
        print(f"  use_aspo               = {self.use_aspo}")
        print(f"  optimizer              = {'AdamW' if use_adamw else 'Adam'}")
        if self.lr_scheduler is not None:
            print(f"  lr_schedule            = {schedule} (total_iters={lr_decay_total_iters})")

        # MC sample storage buffers (allocated in init_storage when store_mc_samples=True)
        self.mc_noise_buf = None
        self.mc_timesteps_buf = None
        self.mc_initial_cfm_loss_buf = None

    def init_storage(self, training_type, num_envs, num_transitions_per_env, obs, actions_shape):
        # create rollout storage
        self.storage = RolloutStorage(
            training_type,
            num_envs,
            num_transitions_per_env,
            obs,
            actions_shape,
            self.device,
        )

        # Allocate MC sample buffers if needed
        if self.store_mc_samples:
            action_dim = actions_shape[0] if isinstance(actions_shape, (tuple, list)) else actions_shape
            N_mc = self.num_mc_samples
            self.mc_noise_buf = torch.zeros(
                num_transitions_per_env, num_envs, N_mc, action_dim, device=self.device
            )
            self.mc_timesteps_buf = torch.zeros(
                num_transitions_per_env, num_envs, N_mc, device=self.device
            )
            self.mc_initial_cfm_loss_buf = torch.zeros(
                num_transitions_per_env, num_envs, N_mc, device=self.device
            )

    def _sample_mc_timesteps(self, batch_size):
        """Sample MC flow timesteps, respecting the discretize_timesteps setting.

        Args:
            batch_size: Number of samples in the batch (used as first dim).

        Returns:
            tau_N_mc: Tensor of shape ``(batch_size, N_mc)`` with sampled timesteps.
        """
        N_mc = self.num_mc_samples
        if self.discretize_timesteps:
            # Sample uniformly from the discrete ODE integration schedule
            num_steps = self.policy.integration_steps
            dt = 1.0 / num_steps
            # Random integers in [0, num_steps)
            indices = torch.randint(0, num_steps, (batch_size, N_mc), device=self.device)
            tau_N_mc = indices.float() * dt
        else:
            tau_N_mc = torch.rand((batch_size, N_mc), device=self.device)
        return tau_N_mc

    def _compute_cfm_target(self, actions_batch, noise_N_mc):
        """Compute the CFM regression target based on the policy's parameterization.

        Args:
            actions_batch: Clean actions, shape ``(batch, action_dim)``.
            noise_N_mc: MC noise samples, shape ``(batch, N_mc, action_dim)``.

        Returns:
            Target tensor, shape ``(batch, N_mc, action_dim)``.

        Targets by parameterization:
            - ``"velocity"``: ``a - eps`` (the conditional velocity field).
            - ``"epsilon"``: ``eps`` (the noise). Loss is independent of action magnitude.
            - ``"data"``: ``a`` (the clean action). Loss is independent of noise magnitude.
        """
        param = self.policy.parameterization
        if param == "velocity":
            return actions_batch[:, None, :] - noise_N_mc
        elif param == "epsilon":
            return noise_N_mc
        elif param == "data":
            return actions_batch[:, None, :].expand_as(noise_N_mc)
        else:
            raise ValueError(f"Unknown parameterization '{param}'")

    def _compute_cfm_loss_terms(self, prediction, target, tau_N_mc):
        """Compute per-sample CFM loss terms with the configured loss mode and reduction.

        Args:
            prediction: Raw network prediction, shape ``(batch, N_mc, action_dim)``.
                Represents velocity, noise, or clean action depending on parameterization.
            target: Regression target, shape ``(batch, N_mc, action_dim)``.
                Must be in the same space as prediction (use ``_compute_cfm_target``).
            tau_N_mc: Flow timesteps, shape ``(batch, N_mc)``.

        Returns:
            l_thetas: Per-sample loss, shape ``(batch, N_mc)``.

        **CFM loss modes:**

        - ``"u"`` (plain matching):
          ``l = reduce_d(||pred - target||^2)``

        - ``"u_but_supervise_as_eps"`` (tau^2-weighted, velocity parameterization only):
          ``l = tau^2 * reduce_d(||pred - target||^2)``

          This mode only applies when ``parameterization="velocity"``. With epsilon
          or data parameterization, the loss is naturally well-scaled without
          tau-based reweighting, so the tau^2 factor is skipped.
        """
        # Squared error per action dimension: (batch, N_mc, action_dim)
        sq_err = (prediction - target) ** 2

        # Reduce over action dimension
        if self.cfm_action_reduction == "sum":
            l_per_sample = sq_err.sum(dim=-1)  # (batch, N_mc)
        else:  # "mean"
            l_per_sample = sq_err.mean(dim=-1)  # (batch, N_mc)

        # Apply loss-mode weighting (only meaningful for velocity parameterization)
        if self.cfm_loss_mode == "u_but_supervise_as_eps" and self.policy.parameterization == "velocity":
            l_per_sample = (tau_N_mc ** 2) * l_per_sample

        return l_per_sample

    def _compute_surrogate(self, ratio, advantage):
        """Compute the clipped surrogate loss element-wise.

        Supports both standard PPO clipping and ASPO (Asymmetric SPO) from FPO++.

        Standard PPO (use_aspo=False):
            loss = max(-A*r, -A*clip(r, 1±eps))
            This is equivalent to minimizing -min(A*r, A*clip(r)).

        ASPO (use_aspo=True):
            For A >= 0: same as PPO clipping (encourages ratio increase).
            For A < 0:  SPO quadratic penalty that always provides gradient signal
                        to pull ratios back toward 1, preventing entropy collapse.

            SPO objective:  psi_SPO(r, A) = r*A - (|A| / (2*eps)) * (r-1)^2
            Negated for minimization: -psi_SPO = -r*A + (|A|/(2*eps)) * (r-1)^2

        Args:
            ratio: Importance sampling ratios. Any shape (element-wise).
            advantage: Advantage estimates. Same shape as ratio.

        Returns:
            Surrogate loss to be MINIMIZED. Same shape as input.
        """
        if self.use_aspo:
            # Positive advantages: standard PPO clipping
            ppo_surr = -torch.min(
                ratio * advantage,
                torch.clamp(ratio, 1.0 - self.clip_param, 1.0 + self.clip_param) * advantage,
            )
            # Negative advantages: SPO quadratic penalty
            # psi_SPO = r*A - (|A|/(2*eps)) * (r-1)^2
            # Negated: -r*A + (|A|/(2*eps)) * (r-1)^2
            spo_surr = (
                -ratio * advantage
                + (torch.abs(advantage) / (2.0 * self.clip_param)) * (ratio - 1.0) ** 2
            )
            return torch.where(advantage >= 0, ppo_surr, spo_surr)
        else:
            # Standard PPO clipping
            surr1 = -advantage * ratio
            surr2 = -advantage * torch.clamp(ratio, 1.0 - self.clip_param, 1.0 + self.clip_param)
            return torch.max(surr1, surr2)

    def _compute_ratio_and_surrogate(self, l_thetas, l_thetas_old, advantages_batch):
        """Compute FPO ratio and surrogate loss from per-sample CFM losses.

        Supports both vanilla FPO (per-action ratio) and FPO++ (per-sample ratio).

        Args:
            l_thetas: Current-policy per-sample CFM loss, shape ``(batch, N_mc)``.
            l_thetas_old: Old-policy per-sample CFM loss, shape ``(batch, N_mc)``.
            advantages_batch: Advantage estimates, shape ``(batch, 1)`` or ``(batch,)``.

        Returns:
            surrogate_loss: Scalar surrogate loss to minimize.
            ratio: Per-action ratio for diagnostics, shape ``(batch,)``.
            exponent: Raw exponent before exp, shape ``(batch,)``.
        """
        adv = torch.squeeze(advantages_batch)  # (batch,)

        # Per-sample loss differences: (batch, N_mc)
        l_diff = l_thetas_old - l_thetas

        # Inner clamp: per-sample, prevents outlier MC samples from dominating
        if self.inner_clamp is not None:
            l_diff = torch.clamp(l_diff, -self.inner_clamp, self.inner_clamp)

        if self.per_sample_ratio:
            # === FPO++ per-sample ratios ===
            # Each MC sample gets its own ratio, clipped independently.
            per_sample_ratios = torch.exp(l_diff)  # (batch, N_mc)
            adv_expanded = adv[:, None].expand_as(per_sample_ratios)  # (batch, N_mc)
            per_sample_surr = self._compute_surrogate(per_sample_ratios, adv_expanded)
            surrogate_loss = per_sample_surr.mean()

            # Diagnostics: per-action average ratio and exponent
            with torch.no_grad():
                ratio = per_sample_ratios.mean(dim=-1)  # (batch,)
                exponent = l_diff.mean(dim=-1)           # (batch,)
        else:
            # === Vanilla FPO per-action ratios ===
            # Average over MC samples first, then exponentiate.
            exponent = l_diff.mean(dim=-1)  # (batch,)

            # Outer clamp: per-action, before exponentiation
            if self.exponent_clip is not None:
                exponent = torch.clamp(exponent, -self.exponent_clip, self.exponent_clip)

            ratio = torch.exp(exponent)  # (batch,)
            surrogate_loss = self._compute_surrogate(ratio, adv).mean()

        return surrogate_loss, ratio, exponent

    def act(self, obs):
        if self.policy.is_recurrent:
            self.transition.hidden_states = self.policy.get_hidden_states()
        # compute the actions and values
        actions = self.policy.act(obs).detach()
        if self.clip_actions is not None:
            actions = torch.clamp(actions, -self.clip_actions, self.clip_actions)
        self.transition.actions = actions
        self.transition.values = self.policy.evaluate(obs).detach()
        # need to record obs before env.step()
        self.transition.observations = obs

        # If storing MC samples, compute and store them at rollout time
        if self.store_mc_samples:
            step = self.storage.step
            actions = self.transition.actions
            batch_size = actions.shape[0]
            action_dim = actions.shape[-1]

            # Extract and normalize actor observations
            obs_actor = self.policy.get_actor_obs(obs)
            obs_actor = self.policy.actor_obs_normalizer(obs_actor)
            obs_dim = obs_actor.shape[-1]

            # Sample MC noise and timesteps
            tau_N_mc = self._sample_mc_timesteps(batch_size)  # (batch, N_mc)
            noise_N_mc = torch.randn(
                (batch_size, self.num_mc_samples, action_dim), device=self.device
            )  # (batch, N_mc, action_dim)

            # Create noised actions
            alpha_tau = tau_N_mc  # (batch, N_mc)
            sigma_tau = 1 - (1 - self.sigma_min) * tau_N_mc  # (batch, N_mc)
            noised_actions = (
                alpha_tau[:, :, None] * actions[:, None, :]
                + sigma_tau[:, :, None] * noise_N_mc
            )  # (batch, N_mc, action_dim)

            # Flatten for network forward pass
            noised_actions_flat = noised_actions.reshape(-1, action_dim)
            obs_flat = obs_actor[:, None, :].expand(-1, self.num_mc_samples, -1).reshape(-1, obs_dim)
            tau_flat = tau_N_mc.reshape(-1, 1)

            # Compute initial CFM loss with current (rollout) policy
            with torch.no_grad():
                pred_raw = self.policy.predict_raw(obs_flat, noised_actions_flat, tau_flat)
                pred_raw = pred_raw.reshape(-1, self.num_mc_samples, action_dim)

            target = self._compute_cfm_target(actions, noise_N_mc)  # (batch, N_mc, action_dim)
            l_thetas = self._compute_cfm_loss_terms(pred_raw, target, tau_N_mc)  # (batch, N_mc)

            # Store into buffers
            self.mc_noise_buf[step].copy_(noise_N_mc)
            self.mc_timesteps_buf[step].copy_(tau_N_mc)
            self.mc_initial_cfm_loss_buf[step].copy_(l_thetas)

        return self.transition.actions

    def process_env_step(self, obs, rewards, dones, extras):
        # update the normalizers
        self.policy.update_normalization(obs)
        if self.rnd:
            self.rnd.update_normalization(obs)

        # Record the rewards and dones
        # Note: we clone here because later on we bootstrap the rewards based on timeouts
        self.transition.rewards = rewards.clone() * self.reward_scaling
        self.transition.dones = dones

        # Compute the intrinsic rewards and add to extrinsic rewards
        if self.rnd:
            # Compute the intrinsic rewards
            self.intrinsic_rewards = self.rnd.get_intrinsic_reward(obs)
            # Add intrinsic rewards to extrinsic rewards
            self.transition.rewards += self.intrinsic_rewards

        # Bootstrapping on time outs
        if "time_outs" in extras:
            self.transition.rewards += self.gamma * torch.squeeze(
                self.transition.values * extras["time_outs"].unsqueeze(1).to(self.device), 1
            )

        # record the transition
        self.storage.add_transitions(self.transition)
        self.transition.clear()
        self.policy.reset(dones)

    def compute_returns(self, obs):
        # compute value for the last step
        last_values = self.policy.evaluate(obs).detach()
        self.storage.compute_returns(
            last_values, self.gamma, self.lam, normalize_advantage=not self.normalize_advantage_per_mini_batch
        )

    def update(self):  # noqa: C901
        if self.store_mc_samples:
            loss_dict = self._update_with_stored_mc_full()
        else:
            loss_dict = self._update_resample_mc()

        # Step LR scheduler (once per update call, not per mini-batch)
        if self.lr_scheduler is not None:
            self.lr_scheduler.step()
            self.learning_rate = self.optimizer.param_groups[0]["lr"]

        return loss_dict

    def _update_resample_mc(self):
        """Update using freshly sampled MC noise/timesteps per mini-batch."""
        mean_value_loss = 0.0
        mean_surrogate_loss = 0.0
        mean_rnd_loss = 0.0 if self.rnd else None
        mean_symmetry_loss = 0.0 if self.symmetry else None

        # --- Diagnostic accumulators ---
        mean_ratio_mean = 0.0
        mean_ratio_min = 0.0
        mean_ratio_max = 0.0
        mean_exponent_mean = 0.0
        mean_exponent_min = 0.0
        mean_exponent_max = 0.0
        mean_clipped_fraction = 0.0
        mean_L_cfm_val = 0.0
        mean_L_cfm_old_val = 0.0
        mean_action_min = 0.0
        mean_action_max = 0.0
        mean_advantages_mean = 0.0
        mean_advantages_std = 0.0
        mean_value_mean = 0.0
        mean_value_std = 0.0

        # generator for mini batches
        if self.policy.is_recurrent:
            generator = self.storage.recurrent_mini_batch_generator(self.num_mini_batches, self.num_learning_epochs)
        else:
            generator = self.storage.mini_batch_generator(self.num_mini_batches, self.num_learning_epochs)

        # store copy of the policy that acted in the env as the old copy for the surrogate objective
        old_policy = deepcopy(self.policy)

        # iterate over batches
        for (
            obs_batch,
            actions_batch,
            target_values_batch,
            advantages_batch,
            returns_batch,
            old_actions_log_prob_batch,
            old_mu_batch,
            old_sigma_batch,
            hid_states_batch,
            masks_batch,
        ) in generator:

            # number of augmentations per sample
            # we start with 1 and increase it if we use symmetry augmentation
            num_aug = 1
            # original batch size
            # we assume policy group is always there and needs augmentation
            original_batch_size = obs_batch.batch_size[0]

            # check if we should normalize advantages per mini batch
            if self.normalize_advantage_per_mini_batch:
                with torch.no_grad():
                    advantages_batch = (advantages_batch - advantages_batch.mean()) / (advantages_batch.std() + 1e-8)

            # Perform symmetric augmentation
            if self.symmetry and self.symmetry["use_data_augmentation"]:
                # augmentation using symmetry
                data_augmentation_func = self.symmetry["data_augmentation_func"]
                # returned shape: [batch_size * num_aug, ...]
                obs_batch, actions_batch = data_augmentation_func(
                    obs=obs_batch,
                    actions=actions_batch,
                    env=self.symmetry["_env"],
                )
                # compute number of augmentations per sample
                # we assume policy group is always there and needs augmentation
                num_aug = int(obs_batch.batch_size[0] / original_batch_size)
                # repeat the rest of the batch
                # -- actor
                # old_actions_log_prob_batch = old_actions_log_prob_batch.repeat(num_aug, 1)
                # -- critic
                target_values_batch = target_values_batch.repeat(num_aug, 1)
                advantages_batch = advantages_batch.repeat(num_aug, 1)
                returns_batch = returns_batch.repeat(num_aug, 1)

            # Critic forward pass
            value_batch = self.policy.evaluate(obs_batch, masks=masks_batch, hidden_states=hid_states_batch[1])

            # --- Surrogate loss (FPO) ---
            # Extract and normalize actor observations
            obs_actor = self.policy.get_actor_obs(obs_batch)  # (batch, obs_dim)
            obs_actor = self.policy.actor_obs_normalizer(obs_actor)  # (batch, obs_dim)

            batch_size = obs_actor.shape[0]
            action_dim = actions_batch.shape[-1]
            obs_dim = obs_actor.shape[-1]

            # Sample MC timesteps and Gaussian noise
            tau_N_mc = self._sample_mc_timesteps(batch_size)  # (batch, N_mc)
            noise_N_mc = torch.randn(
                (batch_size, self.num_mc_samples, action_dim), device=self.device
            )  # (batch, N_mc, action_dim)

            # Create noised actions via optimal transport interpolation
            alpha_tau = tau_N_mc  # (batch, N_mc)
            sigma_tau = 1 - (1 - self.sigma_min) * tau_N_mc  # (batch, N_mc)
            noised_actions_batch = (
                alpha_tau[:, :, None] * actions_batch[:, None, :]
                + sigma_tau[:, :, None] * noise_N_mc
            )  # (batch, N_mc, action_dim)

            # Fold N_mc dimension into batch dimension for network forward pass
            noised_actions_flat = noised_actions_batch.reshape(-1, action_dim)
            obs_flat = obs_actor[:, None, :].expand(-1, self.num_mc_samples, -1).reshape(-1, obs_dim)
            tau_flat = tau_N_mc.reshape(-1, 1)

            # Query raw predictions (current and old policy)
            pred_raw = self.policy.predict_raw(obs_flat, noised_actions_flat, tau_flat)
            pred_raw = pred_raw.reshape(-1, self.num_mc_samples, action_dim)

            with torch.no_grad():
                pred_raw_old = old_policy.predict_raw(obs_flat, noised_actions_flat, tau_flat)
                pred_raw_old = pred_raw_old.reshape(-1, self.num_mc_samples, action_dim)

            target = self._compute_cfm_target(actions_batch, noise_N_mc)  # (batch, N_mc, action_dim)

            # Compute per-sample CFM losses
            l_thetas = self._compute_cfm_loss_terms(pred_raw, target, tau_N_mc)
            l_thetas_old = self._compute_cfm_loss_terms(pred_raw_old, target, tau_N_mc)

            # Compute ratio and surrogate loss (handles FPO vs FPO++ paths)
            surrogate_loss, ratio, exponent = self._compute_ratio_and_surrogate(
                l_thetas, l_thetas_old, advantages_batch
            )

            # Diagnostics: average CFM losses over MC samples
            with torch.no_grad():
                L_cfm = torch.mean(l_thetas, dim=-1)
                L_cfm_old = torch.mean(l_thetas_old, dim=-1)

            # --- Accumulate diagnostics ---
            with torch.no_grad():
                mean_ratio_mean += ratio.mean().item()
                mean_ratio_min += ratio.min().item()
                mean_ratio_max += ratio.max().item()
                mean_exponent_mean += exponent.mean().item()
                mean_exponent_min += exponent.min().item()
                mean_exponent_max += exponent.max().item()
                mean_clipped_fraction += (torch.abs(ratio - 1.0) > self.clip_param).float().mean().item()
                mean_L_cfm_val += L_cfm.mean().item()
                mean_L_cfm_old_val += L_cfm_old.mean().item()
                mean_action_min += actions_batch.min().item()
                mean_action_max += actions_batch.max().item()
                adv_squeezed = torch.squeeze(advantages_batch)
                mean_advantages_mean += adv_squeezed.mean().item()
                mean_advantages_std += adv_squeezed.std().item()
                mean_value_mean += value_batch.mean().item()
                mean_value_std += value_batch.std().item()

            # Value function loss
            if self.use_clipped_value_loss:
                value_clipped = target_values_batch + (value_batch - target_values_batch).clamp(
                    -self.clip_param, self.clip_param
                )
                value_losses = (value_batch - returns_batch).pow(2)
                value_losses_clipped = (value_clipped - returns_batch).pow(2)
                value_loss = torch.max(value_losses, value_losses_clipped).mean()
            else:
                value_loss = (returns_batch - value_batch).pow(2).mean()

            loss = surrogate_loss + self.value_loss_coef * value_loss

            # Symmetry loss
            if self.symmetry:
                raise Exception("Untested for Flow Matching Policies")
                # obtain the symmetric actions
                # if we did augmentation before then we don't need to augment again
                if not self.symmetry["use_data_augmentation"]:
                    data_augmentation_func = self.symmetry["data_augmentation_func"]
                    obs_batch, _ = data_augmentation_func(obs=obs_batch, actions=None, env=self.symmetry["_env"])
                    # compute number of augmentations per sample
                    num_aug = int(obs_batch.shape[0] / original_batch_size)

                # actions predicted by the actor for symmetrically-augmented observations
                mean_actions_batch = self.policy.act_inference(obs_batch.detach().clone())

                # compute the symmetrically augmented actions
                # note: we are assuming the first augmentation is the original one.
                #   We do not use the action_batch from earlier since that action was sampled from the distribution.
                #   However, the symmetry loss is computed using the mean of the distribution.
                action_mean_orig = mean_actions_batch[:original_batch_size]
                _, actions_mean_symm_batch = data_augmentation_func(
                    obs=None, actions=action_mean_orig, env=self.symmetry["_env"]
                )

                # compute the loss (we skip the first augmentation as it is the original one)
                mse_loss = torch.nn.MSELoss()
                symmetry_loss = mse_loss(
                    mean_actions_batch[original_batch_size:], actions_mean_symm_batch.detach()[original_batch_size:]
                )
                # add the loss to the total loss
                if self.symmetry["use_mirror_loss"]:
                    loss += self.symmetry["mirror_loss_coeff"] * symmetry_loss
                else:
                    symmetry_loss = symmetry_loss.detach()

            # Random Network Distillation loss
            # TODO: Move this processing to inside RND module.
            if self.rnd:
                # extract the rnd_state
                # TODO: Check if we still need torch no grad. It is just an affine transformation.
                with torch.no_grad():
                    rnd_state_batch = self.rnd.get_rnd_state(obs_batch[:original_batch_size])
                    rnd_state_batch = self.rnd.state_normalizer(rnd_state_batch)
                # predict the embedding and the target
                predicted_embedding = self.rnd.predictor(rnd_state_batch)
                target_embedding = self.rnd.target(rnd_state_batch).detach()
                # compute the loss as the mean squared error
                mseloss = torch.nn.MSELoss()
                rnd_loss = mseloss(predicted_embedding, target_embedding)

            # Compute the gradients
            # -- For FPO
            self.optimizer.zero_grad()
            loss.backward()
            # -- For RND
            if self.rnd:
                self.rnd_optimizer.zero_grad()  # type: ignore
                rnd_loss.backward()

            # Collect gradients from all GPUs
            if self.is_multi_gpu:
                self.reduce_parameters()

            # Apply the gradients
            # -- For FPO
            nn.utils.clip_grad_norm_(self.policy.parameters(), self.max_grad_norm)
            self.optimizer.step()
            # -- For RND
            if self.rnd_optimizer:
                self.rnd_optimizer.step()

            # Store the losses
            mean_value_loss += value_loss.item()
            mean_surrogate_loss += surrogate_loss.item()
            # mean_entropy += entropy_batch.mean().item()
            # -- RND loss
            if mean_rnd_loss is not None:
                mean_rnd_loss += rnd_loss.item()
            # -- Symmetry loss
            # if mean_symmetry_loss is not None:
            #     mean_symmetry_loss += symmetry_loss.item()

        # -- For FPO
        num_updates = self.num_learning_epochs * self.num_mini_batches
        mean_value_loss /= num_updates
        mean_surrogate_loss /= num_updates
        # mean_entropy /= num_updates
        # -- For RND
        if mean_rnd_loss is not None:
            mean_rnd_loss /= num_updates
        # -- For Symmetry
        # if mean_symmetry_loss is not None:
        #     mean_symmetry_loss /= num_updates
        # -- Clear the storage
        self.storage.clear()

        # construct the loss dictionary
        loss_dict = {
            "value_function": mean_value_loss,
            "surrogate": mean_surrogate_loss,
            # "entropy": mean_entropy,
        }
        if self.rnd:
            loss_dict["rnd"] = mean_rnd_loss
        if self.symmetry:
            loss_dict["symmetry"] = mean_symmetry_loss

        # --- FPO diagnostics ---
        loss_dict["fpo/ratio_mean"] = mean_ratio_mean / num_updates
        loss_dict["fpo/ratio_min"] = mean_ratio_min / num_updates
        loss_dict["fpo/ratio_max"] = mean_ratio_max / num_updates
        loss_dict["fpo/exponent_mean"] = mean_exponent_mean / num_updates
        loss_dict["fpo/exponent_min"] = mean_exponent_min / num_updates
        loss_dict["fpo/exponent_max"] = mean_exponent_max / num_updates
        loss_dict["fpo/clipped_fraction"] = mean_clipped_fraction / num_updates
        loss_dict["fpo/L_cfm"] = mean_L_cfm_val / num_updates
        loss_dict["fpo/L_cfm_old"] = mean_L_cfm_old_val / num_updates
        loss_dict["fpo/action_min"] = mean_action_min / num_updates
        loss_dict["fpo/action_max"] = mean_action_max / num_updates
        loss_dict["fpo/advantages_mean"] = mean_advantages_mean / num_updates
        loss_dict["fpo/advantages_std"] = mean_advantages_std / num_updates
        loss_dict["fpo/value_mean"] = mean_value_mean / num_updates
        loss_dict["fpo/value_std"] = mean_value_std / num_updates

        return loss_dict

    def _update_with_stored_mc_full(self):
        """Update using MC samples stored at rollout time.

        This path replicates the mini-batch indexing from ``RolloutStorage.mini_batch_generator``
        so that the same batch indices can be applied to the MC storage buffers.
        """
        mean_value_loss = 0.0
        mean_surrogate_loss = 0.0
        mean_rnd_loss = 0.0 if self.rnd else None

        # --- Diagnostic accumulators ---
        mean_ratio_mean = 0.0
        mean_ratio_min = 0.0
        mean_ratio_max = 0.0
        mean_exponent_mean = 0.0
        mean_exponent_min = 0.0
        mean_exponent_max = 0.0
        mean_clipped_fraction = 0.0
        mean_L_cfm_val = 0.0
        mean_L_cfm_old_val = 0.0
        mean_action_min = 0.0
        mean_action_max = 0.0
        mean_advantages_mean = 0.0
        mean_advantages_std = 0.0
        mean_value_mean = 0.0
        mean_value_std = 0.0

        # --- Flatten storage tensors (same as mini_batch_generator) ---
        batch_size = self.storage.num_envs * self.storage.num_transitions_per_env
        mini_batch_size = batch_size // self.num_mini_batches

        observations_flat = self.storage.observations.flatten(0, 1)
        actions_flat = self.storage.actions.flatten(0, 1)
        values_flat = self.storage.values.flatten(0, 1)
        returns_flat = self.storage.returns.flatten(0, 1)
        advantages_flat = self.storage.advantages.flatten(0, 1)

        # Flatten MC buffers
        mc_noise_flat = self.mc_noise_buf.flatten(0, 1)                # (B, N_mc, action_dim)
        mc_timesteps_flat = self.mc_timesteps_buf.flatten(0, 1)        # (B, N_mc)
        mc_initial_cfm_flat = self.mc_initial_cfm_loss_buf.flatten(0, 1)  # (B, N_mc)

        indices = torch.randperm(self.num_mini_batches * mini_batch_size, requires_grad=False, device=self.device)

        for epoch in range(self.num_learning_epochs):
            for i in range(self.num_mini_batches):
                start = i * mini_batch_size
                end = (i + 1) * mini_batch_size
                batch_idx = indices[start:end]

                obs_batch = observations_flat[batch_idx]
                actions_batch = actions_flat[batch_idx]
                target_values_batch = values_flat[batch_idx]
                advantages_batch = advantages_flat[batch_idx]
                returns_batch = returns_flat[batch_idx]

                noise_N_mc = mc_noise_flat[batch_idx]              # (mb, N_mc, action_dim)
                tau_N_mc = mc_timesteps_flat[batch_idx]            # (mb, N_mc)
                initial_cfm_loss = mc_initial_cfm_flat[batch_idx]  # (mb, N_mc)

                if self.normalize_advantage_per_mini_batch:
                    with torch.no_grad():
                        advantages_batch = (advantages_batch - advantages_batch.mean()) / (
                            advantages_batch.std() + 1e-8
                        )

                # Critic forward pass
                value_batch = self.policy.evaluate(obs_batch)

                # --- Surrogate loss using stored MC samples ---
                obs_actor = self.policy.get_actor_obs(obs_batch)
                obs_actor = self.policy.actor_obs_normalizer(obs_actor)

                mb_size = obs_actor.shape[0]
                action_dim = actions_batch.shape[-1]
                obs_dim = obs_actor.shape[-1]

                # Re-create noised actions from stored noise and timesteps
                alpha_tau = tau_N_mc
                sigma_tau = 1 - (1 - self.sigma_min) * tau_N_mc
                noised_actions = (
                    alpha_tau[:, :, None] * actions_batch[:, None, :]
                    + sigma_tau[:, :, None] * noise_N_mc
                )

                # Flatten for network
                noised_actions_flat_mb = noised_actions.reshape(-1, action_dim)
                obs_flat_mb = obs_actor[:, None, :].expand(-1, self.num_mc_samples, -1).reshape(-1, obs_dim)
                tau_flat_mb = tau_N_mc.reshape(-1, 1)

                # Current policy raw prediction
                pred_raw = self.policy.predict_raw(obs_flat_mb, noised_actions_flat_mb, tau_flat_mb)
                pred_raw = pred_raw.reshape(-1, self.num_mc_samples, action_dim)

                target = self._compute_cfm_target(actions_batch, noise_N_mc)

                # Current-policy CFM loss
                l_thetas = self._compute_cfm_loss_terms(pred_raw, target, tau_N_mc)

                # Compute ratio and surrogate loss (handles FPO vs FPO++ paths)
                surrogate_loss, ratio, exponent = self._compute_ratio_and_surrogate(
                    l_thetas, initial_cfm_loss, advantages_batch
                )

                # Diagnostics: average CFM losses over MC samples
                with torch.no_grad():
                    L_cfm = torch.mean(l_thetas, dim=-1)
                    L_cfm_old = torch.mean(initial_cfm_loss, dim=-1)

                # --- Accumulate diagnostics ---
                with torch.no_grad():
                    mean_ratio_mean += ratio.mean().item()
                    mean_ratio_min += ratio.min().item()
                    mean_ratio_max += ratio.max().item()
                    mean_exponent_mean += exponent.mean().item()
                    mean_exponent_min += exponent.min().item()
                    mean_exponent_max += exponent.max().item()
                    mean_clipped_fraction += (torch.abs(ratio - 1.0) > self.clip_param).float().mean().item()
                    mean_L_cfm_val += L_cfm.mean().item()
                    mean_L_cfm_old_val += L_cfm_old.mean().item()
                    mean_action_min += actions_batch.min().item()
                    mean_action_max += actions_batch.max().item()
                    adv_squeezed = torch.squeeze(advantages_batch)
                    mean_advantages_mean += adv_squeezed.mean().item()
                    mean_advantages_std += adv_squeezed.std().item()
                    mean_value_mean += value_batch.mean().item()
                    mean_value_std += value_batch.std().item()

                # Value function loss
                if self.use_clipped_value_loss:
                    value_clipped = target_values_batch + (value_batch - target_values_batch).clamp(
                        -self.clip_param, self.clip_param
                    )
                    value_losses = (value_batch - returns_batch).pow(2)
                    value_losses_clipped = (value_clipped - returns_batch).pow(2)
                    value_loss = torch.max(value_losses, value_losses_clipped).mean()
                else:
                    value_loss = (returns_batch - value_batch).pow(2).mean()

                loss = surrogate_loss + self.value_loss_coef * value_loss

                # RND loss
                if self.rnd:
                    with torch.no_grad():
                        rnd_state_batch = self.rnd.get_rnd_state(obs_batch)
                        rnd_state_batch = self.rnd.state_normalizer(rnd_state_batch)
                    predicted_embedding = self.rnd.predictor(rnd_state_batch)
                    target_embedding = self.rnd.target(rnd_state_batch).detach()
                    rnd_loss = torch.nn.MSELoss()(predicted_embedding, target_embedding)

                # Gradient step
                self.optimizer.zero_grad()
                loss.backward()
                if self.rnd:
                    self.rnd_optimizer.zero_grad()
                    rnd_loss.backward()
                if self.is_multi_gpu:
                    self.reduce_parameters()
                nn.utils.clip_grad_norm_(self.policy.parameters(), self.max_grad_norm)
                self.optimizer.step()
                if self.rnd_optimizer:
                    self.rnd_optimizer.step()

                mean_value_loss += value_loss.item()
                mean_surrogate_loss += surrogate_loss.item()
                if mean_rnd_loss is not None:
                    mean_rnd_loss += rnd_loss.item()

        # Normalize
        num_updates = self.num_learning_epochs * self.num_mini_batches
        mean_value_loss /= num_updates
        mean_surrogate_loss /= num_updates
        if mean_rnd_loss is not None:
            mean_rnd_loss /= num_updates
        self.storage.clear()

        loss_dict = {
            "value_function": mean_value_loss,
            "surrogate": mean_surrogate_loss,
        }
        if self.rnd:
            loss_dict["rnd"] = mean_rnd_loss

        # --- FPO diagnostics ---
        loss_dict["fpo/ratio_mean"] = mean_ratio_mean / num_updates
        loss_dict["fpo/ratio_min"] = mean_ratio_min / num_updates
        loss_dict["fpo/ratio_max"] = mean_ratio_max / num_updates
        loss_dict["fpo/exponent_mean"] = mean_exponent_mean / num_updates
        loss_dict["fpo/exponent_min"] = mean_exponent_min / num_updates
        loss_dict["fpo/exponent_max"] = mean_exponent_max / num_updates
        loss_dict["fpo/clipped_fraction"] = mean_clipped_fraction / num_updates
        loss_dict["fpo/L_cfm"] = mean_L_cfm_val / num_updates
        loss_dict["fpo/L_cfm_old"] = mean_L_cfm_old_val / num_updates
        loss_dict["fpo/action_min"] = mean_action_min / num_updates
        loss_dict["fpo/action_max"] = mean_action_max / num_updates
        loss_dict["fpo/advantages_mean"] = mean_advantages_mean / num_updates
        loss_dict["fpo/advantages_std"] = mean_advantages_std / num_updates
        loss_dict["fpo/value_mean"] = mean_value_mean / num_updates
        loss_dict["fpo/value_std"] = mean_value_std / num_updates

        return loss_dict

    """
    Helper functions
    """

    def broadcast_parameters(self):
        """Broadcast model parameters to all GPUs."""
        # obtain the model parameters on current GPU
        model_params = [self.policy.state_dict()]
        if self.rnd:
            model_params.append(self.rnd.predictor.state_dict())
        # broadcast the model parameters
        torch.distributed.broadcast_object_list(model_params, src=0)
        # load the model parameters on all GPUs from source GPU
        self.policy.load_state_dict(model_params[0])
        if self.rnd:
            self.rnd.predictor.load_state_dict(model_params[1])

    def reduce_parameters(self):
        """Collect gradients from all GPUs and average them.

        This function is called after the backward pass to synchronize the gradients across all GPUs.
        """
        # Create a tensor to store the gradients
        grads = [param.grad.view(-1) for param in self.policy.parameters() if param.grad is not None]
        if self.rnd:
            grads += [param.grad.view(-1) for param in self.rnd.parameters() if param.grad is not None]
        all_grads = torch.cat(grads)

        # Average the gradients across all GPUs
        torch.distributed.all_reduce(all_grads, op=torch.distributed.ReduceOp.SUM)
        all_grads /= self.gpu_world_size

        # Get all parameters
        all_params = self.policy.parameters()
        if self.rnd:
            all_params = chain(all_params, self.rnd.parameters())

        # Update the gradients for all parameters with the reduced gradients
        offset = 0
        for param in all_params:
            if param.grad is not None:
                numel = param.numel()
                # copy data back from shared buffer
                param.grad.data.copy_(all_grads[offset : offset + numel].view_as(param.grad.data))
                # update the offset for the next parameter
                offset += numel
