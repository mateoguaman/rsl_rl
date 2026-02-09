# Implementation Plan for FPO++

## Changes needed to get FPO compared with PPO


### Change logprob ratio to diff of flow-matching losses

In traditional PPO, the policy loss is implemented as follows:

```python
# Surrogate loss
ratio = torch.exp(actions_log_prob_batch - torch.squeeze(old_actions_log_prob_batch))
surrogate = -torch.squeeze(advantages_batch) * ratio
surrogate_clipped = -torch.squeeze(advantages_batch) * torch.clamp(
    ratio, 1.0 - self.clip_param, 1.0 + self.clip_param
)
surrogate_loss = torch.max(surrogate, surrogate_clipped).mean()
```

In FPO, we are going to replace the policy surrogate loss with the following:

```python
# Surrogate loss

# Hyperparams
sigma_min = 1e-5
N_mc = config.num_mc_samples

tau_N_mc = uniform_sample(0, 1, (batch, N_mc))  # pseudocode, (batch, N_mc)
noise_N_mc = standard_gaussian_sample(batch, N_mc, action_dim)  # pseudocode, (batch, N_mc, action_dim)
alpha_tau = tau_N_mc  # Following optimal transport schedule (i.e. linear interpolation), (batch, N_mc)
sigma_tau = 1 - (1 - sigma_min)*tau_N_mc  # (batch, N_mc)

# actions_batch should have dims (batch_dim, action_dim)
noised_actions = alpha_tau[:, :, None] * actions_batch[:, None, :] + sigma_tau[:, :, None] * noise_N_mc  # a_t^{\tau_i} in Eq. 9, (batch, N_mc, action_dim)

# Fold N_mc dim dimension into batch dimension to pass through network
noised_actions = noised_actions.reshape(-1, action_dim)  # (batch*N_mc, action_dim)
obs_batch = obs_batch[:, None, :].expand(-1, N_mc, -1).reshape(-1, obs_dim)  # (batch*N_mc, obs_dim)
tau_flat = tau_N_mc.reshape(-1)  # (batch*N_mc)

pred_vel = vel_model(noised_actions, tau_flat, obs_batch)  # (batch*N_mc, action_dim)
pred_vel = pred_vel.reshape(-1, N_mc, action_dim) # (batch, N_mc, action_dim)

with torch.no_grad():
    pred_vel_old = vel_model_old(noised_actions, tau_flat, obs_batch)
    pred_vel_old = pred_vel_old.reshape(-1, N_mc, action_dim)

target_vel = actions_batch[:, None, :] - noise_N_mc  # (batch, N_mc, action_dim)
l_thetas = ((pred_vel-target_vel)**2).sum(dim=-1)  # (batch, N_mc)
l_thetas_old = ((pred_vel_old-target_vel)**2).sum(dim=-1)  # (batch, N_mc)
L_cfm = torch.mean(l_thetas, dim=-1)  # (batch,)
L_cfm_old = torch.mean(l_thetas_old, dim=-1)  # (batch,)
ratio = torch.exp(L_cfm_old - L_cfm)  # (batch,)
surrogate = -torch.squeeze(advantages_batch) * ratio  # (batch,)
surrogate_clipped = -torch.squeeze(advantages_batch) * torch.clamp(
    ratio, 1.0 - self.clip_param, 1.0 + self.clip_param
)  # (batch,)
surrogate_loss = torch.max(surrogate, surrogate_clipped).mean()  # (1,)
```

New things compared to PPO:

1. Hyperparameters `sigma_min` and `N_mc` should probably be defined somewhere else 
2. Need to store vel_model_old weights
3. Make sure action_dim and obs_dim are accessible
4. Modify actor network to take in `(noised_action, tau, obs)` instead of just `(obs)`
5. Implement an ODE solver in actor's `act` function to sample gaussian noise, and then integrate for `n` timesteps using Euler integration
6. Implement timestep embedding in actor
7. Implement the FPO algorithm above

## Changes needed to get FPO++ compared with FPO
In FPO++, the authors introduce a couple of changes TODO