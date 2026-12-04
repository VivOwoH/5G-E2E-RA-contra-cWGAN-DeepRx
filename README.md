# 5G-E2E-RA-contra-cWGAN-DeepRx

Contrastive conditional Wasserstein GAN (cWGAN) channel surrogates for end-to-end (E2E) learning over unknown channels, evaluated with a DeepRx neural receiver on a 5G NR-like OFDM grid.

## Background

E2E learning trains a neural transmitter (mapper) and a neural receiver together by backpropagating a loss through the whole link. That requires a differentiable channel. A real channel is unknown, so a common workaround is to train a conditional GAN as a differentiable **channel surrogate** and train the transmitter through it.

A surrogate can support E2E training while still modelling little of the channel, for example by ignoring its condition (the channel estimate) or its latent noise. This project looks at how to make the surrogate actually use its condition:

- **RA-GAN**: the residual-aided GAN surrogate from the literature, reproduced as the benchmark.
- **RA-WGAN**: a residual Wasserstein surrogate built from the RA-GAN design, with convolutional layers, WGAN-GP and a split critic. The generator size matches RA-GAN's.
- **RA-WGAN + C2C**: RA-WGAN plus a condition-contrastive loss. It extends the ContraGAN conditional contrastive (2C) loss from discrete class labels to continuous, high-dimensional conditions such as the channel estimate.

All surrogates use a residual generator, `ỹ = x + f(x, ĥ, N₀, z)`, conditioned on the transmitted symbols `x`, the channel estimate `ĥ`, the noise level `N₀` and the latent noise `z`.

To check the surrogates, the notebooks train each one, then train a receiver on surrogate output and test it on the real channel (train on synthetic, test on real). They also measure condition use directly: bias and spread, conditional MMD, and shuffle tests.

## Repository structure

```
.
├── RAGAN_paper_setup_contrastive_torch.ipynb   # Paper setups: RA-GAN vs RA-WGAN vs RA-WGAN + contrastive
├── CWGAN_ofdm_contrastive_v2_torch.ipynb       # OFDM setup: RA-WGAN + contrastive with DeepRx
├── losses/                                     # Saved training histories and evaluation outputs (.pkl)
├── *.pdf                                       # Figures exported from the notebooks
└── README.md
```

### `RAGAN_paper_setup_contrastive_torch.ipynb`

This notebook reproduces the RA-GAN paper settings (AWGN and flat block Rayleigh fading, single training SNR) and compares three surrogates: RA-GAN, RA-WGAN and RA-WGAN + contrastive.

1. Configuration and channels
2. Networks
3. Training in the RA-GAN order (discriminator, generator, receiver, transmitter) with best-validation checkpointing
4. Receiver trained on surrogate output and tested on the real channel
5. Runs over every channel, arm and seed
6. Condition-use metrics on the selected checkpoints

### `CWGAN_ofdm_contrastive_v2_torch.ipynb`

This notebook applies RA-WGAN + contrastive to a 5G NR-like OFDM resource grid, starting with AWGN and flat Rayleigh, with TDL channels also available.

1. Configuration; grid, pilots and channels
2. Networks: DeepRx (reduced to 5 residual blocks), neural mapper, RA-WGAN generator, split critic and the 2C loss
3. Evaluation helpers: BER and slot BLER, a perfect-CSI classical receiver, generator fidelity and residual MMD
4. **Section 1, QAM + GAN + DeepRx:** trains the surrogate on real (QAM `x`, `y`) pairs, then compares DeepRx trained on the real channel with DeepRx trained on the surrogate, against a perfect-CSI reference
5. **Section 2, E2E:** trains an SNR-adaptive mapper with DeepRx through the offline surrogate

### Losses

Pickled training histories and evaluation outputs saved by the notebooks in `losses/`. File prefixes show where each file came from:

- `paper_setup_*` and `con_2p_c2_*`: paper-setup notebook
- `v2_section1*` and `v2_section2_*`: OFDM notebook, sections 1 and 2 (per channel: AWGN, Rayleigh, TDL-A/B/C)

Model weights (`eval_weights/`) are not tracked.

## Requirements

- Python 3
- PyTorch
- NumPy, Matplotlib, tqdm
- [Sionna](https://github.com/NVlabs/sionna), at least 2.2.0 (torch, not TensorFlow), used by the OFDM notebook for channel models
