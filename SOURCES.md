# Model sources

- [SAC Hopper-v3](https://huggingface.co/sb3/sac-Hopper-v3) — SB3 zip metadata: SAC MLP policy, 11 observation inputs, 3 bounded actions, 2×256 hidden layers (ReLU); 1,000,000 timesteps. Zip metadata records `use_sde: false`, learning rate 3e-4, batch size 256, γ=0.99, τ=0.005, automatic entropy coefficient.
  - `sac.zip` SHA-256: `79157a5e47acb2a89d272891d3573040ab2638f592f440989365638084a3fd54`
- [TD3 Hopper-v3](https://huggingface.co/sb3/td3-Hopper-v3) — SB3 zip metadata: TD3 MLP policy, 11 observation inputs, 3 bounded actions, hidden layers of width 400 and 300 (ReLU); 1,000,000 timesteps. Zip metadata records batch size 256, γ=0.99, τ=0.005, target policy noise 0.2, noise clip 0.5, policy delay 2.
  - `td3.zip` SHA-256: `485b7c8f76dac287a19338604d0f40913a74928cee5ffa42775993ae45ac241e`

Layer widths were verified from actor tensor sizes and hyperparameters from archive metadata; model weight and optimizer pickle files were not loaded or executed. Both archives report Stable-Baselines3 1.5.1a8.
