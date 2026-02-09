# Copyright (c) 2021-2025, ETH Zurich and NVIDIA CORPORATION
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

from __future__ import annotations

import torch
import torch.nn as nn
# from torch.distributions import Normal

from rsl_rl.networks import MLP, EmpiricalNormalization


class FlowActorCritic(nn.Module):
    is_recurrent = False

    def __init__(
        self,
        obs,
        obs_groups,
        num_actions,
        actor_obs_normalization=False,
        critic_obs_normalization=False,
        actor_hidden_dims=[256, 256, 256],
        critic_hidden_dims=[256, 256, 256],
        time_emb_dim=8,
        integration_steps=50,
        inference_integration_steps=5,
        activation="elu",
        **kwargs,
    ):
        if kwargs:
            print(
                "FlowActorCritic.__init__ got unexpected arguments, which will be ignored: "
                + str([key for key in kwargs.keys()])
            )
        super().__init__()

        # get the observation dimensions
        self.obs_groups = obs_groups
        num_actor_obs = 0
        for obs_group in obs_groups["policy"]:
            assert len(obs[obs_group].shape) == 2, "The FlowActorCritic module only supports 1D observations."
            num_actor_obs += obs[obs_group].shape[-1]
        num_critic_obs = 0
        for obs_group in obs_groups["critic"]:
            assert len(obs[obs_group].shape) == 2, "The FlowActorCritic module only supports 1D observations."
            num_critic_obs += obs[obs_group].shape[-1]

        self.time_emb_dim = time_emb_dim
        assert time_emb_dim % 2 == 0, "The dimension of the timestep embedding must be an even number."

        self.integration_steps = integration_steps
        self.inference_integration_steps = inference_integration_steps

        # store obs dims and action dims
        self.num_actions = num_actions
        self.num_actor_obs = num_actor_obs
        self.num_critic_obs = num_critic_obs

        # actor
        self.actor = MLP(
            num_actor_obs+num_actions+time_emb_dim, 
            num_actions, 
            actor_hidden_dims, 
            activation
        )
        # actor observation normalization
        self.actor_obs_normalization = actor_obs_normalization
        if actor_obs_normalization:
            self.actor_obs_normalizer = EmpiricalNormalization(num_actor_obs)
        else:
            self.actor_obs_normalizer = torch.nn.Identity()
        print(f"Actor MLP: {self.actor}")

        # critic
        self.critic = MLP(num_critic_obs, 1, critic_hidden_dims, activation)
        # critic observation normalization
        self.critic_obs_normalization = critic_obs_normalization
        if critic_obs_normalization:
            self.critic_obs_normalizer = EmpiricalNormalization(num_critic_obs)
        else:
            self.critic_obs_normalizer = torch.nn.Identity()
        print(f"Critic MLP: {self.critic}")

    def reset(self, dones=None):
        pass

    def forward(self):
        raise NotImplementedError

    def embed_timestep(self, t):
        # Implementation from https://github.com/akanazawa/fpo/blob/418c2554f7cd22d52e14c07d951280929d73bf2f/playground/src/flow_policy/fpo.py#L163
        # t: (b, 1)
        freqs = 2**torch.arange(self.time_emb_dim//2, device=t.device)
        scaled_t = t * freqs
        return torch.cat([torch.cos(scaled_t), torch.sin(scaled_t)], dim=-1)

    def predict_velocity(self, obs_batch, noisy_action_batch, timestep_batch):
        """Predict the velocity field for the given observations, noisy actions, and timesteps.

        Note: This method expects normalized, flat observation tensors. Callers must apply
        ``get_actor_obs`` and ``actor_obs_normalizer`` before passing observations here.
        The ``act`` and ``ode_integration`` methods handle this automatically.

        Args:
            obs_batch: Normalized flat actor observations, shape ``(batch, obs_dim)``.
            noisy_action_batch: Noised actions, shape ``(batch, action_dim)``.
            timestep_batch: Flow timesteps, shape ``(batch, 1)``.

        Returns:
            Predicted velocity, shape ``(batch, action_dim)``.
        """
        t_emb = self.embed_timestep(timestep_batch)
        actor_input = torch.cat([obs_batch, noisy_action_batch, t_emb], dim=-1)
        pred_vel = self.actor(actor_input)
        return pred_vel

    def ode_integration(self, obs, num_steps):
        # Sample random noise of the dimensionality of the actions
        batch_size = obs.shape[0]
        x = torch.randn(batch_size, self.num_actions, device=obs.device)
        dt = 1.0 / num_steps

        for i in range(num_steps):
            t = torch.full((batch_size, 1), i*dt, device=obs.device)
            pred_vel = self.predict_velocity(obs, x, t)
            x = x + dt * pred_vel  # Euler integration
        
        return x

    def act(self, obs, **kwargs):
        obs = self.get_actor_obs(obs)
        obs = self.actor_obs_normalizer(obs)
        # self.update_distribution(obs)
        action = self.ode_integration(obs, self.integration_steps)
        return action

    def act_inference(self, obs):
        obs = self.get_actor_obs(obs)
        obs = self.actor_obs_normalizer(obs)
        action = self.ode_integration(obs, self.inference_integration_steps)
        return action

    def evaluate(self, obs, **kwargs):
        obs = self.get_critic_obs(obs)
        obs = self.critic_obs_normalizer(obs)
        return self.critic(obs)

    def get_actor_obs(self, obs):
        obs_list = []
        for obs_group in self.obs_groups["policy"]:
            obs_list.append(obs[obs_group])
        return torch.cat(obs_list, dim=-1)

    def get_critic_obs(self, obs):
        obs_list = []
        for obs_group in self.obs_groups["critic"]:
            obs_list.append(obs[obs_group])
        return torch.cat(obs_list, dim=-1)

    def update_normalization(self, obs):
        if self.actor_obs_normalization:
            actor_obs = self.get_actor_obs(obs)
            self.actor_obs_normalizer.update(actor_obs)
        if self.critic_obs_normalization:
            critic_obs = self.get_critic_obs(obs)
            self.critic_obs_normalizer.update(critic_obs)

    def load_state_dict(self, state_dict, strict=True):
        """Load the parameters of the actor-critic model.

        Args:
            state_dict (dict): State dictionary of the model.
            strict (bool): Whether to strictly enforce that the keys in state_dict match the keys returned by this
                           module's state_dict() function.

        Returns:
            bool: Whether this training resumes a previous training. This flag is used by the `load()` function of
                  `OnPolicyRunner` to determine how to load further parameters (relevant for, e.g., distillation).
        """

        super().load_state_dict(state_dict, strict=strict)
        return True  # training resumes
