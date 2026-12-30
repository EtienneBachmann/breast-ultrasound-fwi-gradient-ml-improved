# Learning the first update in breast ultrasound full-waveform inversion

We study **2D breast ultrasound imaging in a ring-array configuration**, using simulated breast phantoms. Can a neural network use the first acoustic gradient to recover more of the sound-speed structure than a conventional optimization step?

**Our contribution is a learned update to the sound-speed model.** At the start of each frequency band, a wave solver computes the gradient of the data misfit. A U-Net (N1-aug) takes that gradient, the current model and acquisition descriptors and predicts a change in sound speed at each pixel. We add that change to the model, enforce physical bounds and resume conventional full-waveform inversion (FWI).

![Phantom C across three frequency bands. Each row shows the starting model, paired FWI and ML speed updates, the two resulting models and the reference.](figures/C_multiband.png)

[Open the full-resolution figure](figures/C_multiband.png) · [Run the CPU example](#reproduce-the-figures) · [Train and run the ML model](ml/README.md)

## What changes after one step?

At the start of each band, L-BFGS has no curvature history. Its first search direction is the negative gradient. A line search selects one step length for the whole image. **N1-aug learns a spatially varying update** from that same gradient, the starting model and acquisition descriptors.

Read across each row from the shared starting model. The first pair shows the speed changes actually applied after enforcing the 1,470–1,650 m/s bounds. The next pair shows the resulting models. Compare both with the reference on the right. Blue and red indicate decreases and increases in sound speed on a shared nonlinear scale. The model maps use a linear scale.

| Phantom C | Grid | Start | One FWI step | One ML update | RMSE reduction |
|---|---:|---:|---:|---:|---:|
| [G1 · 91–181 kHz](figures/C.png) | 64 × 64 | 19.49 | 16.64 | 10.05 | 39.6% |
| [G2 · 181–363 kHz](figures/C_g2.png) | 128 × 128 | 15.31 | 13.42 | 5.44 | 59.5% |
| [G3 · 363–726 kHz](figures/C_g3.png) | 256 × 256 | 12.90 | 12.37 | 5.40 | 56.3% |

Values are root mean square errors (RMSE) in m/s within the region of interest. The reduction is relative to one FWI step. G1 starts from homogeneous water. G2 and G3 each start from the preceding band’s reconstruction, which already includes a learned update. Compare methods **within a row** because the reference resolution changes across bands. We chose C for this illustration after inspecting the first-band results.

## Train and run the ML model

The repository includes a clean-room U-Net, a supervised training loop and an inference script. They consume archived synthetic sound-speed models, gradients and references. The archived gradients came from the private research solver. **This repository includes no wave solver or FWI optimizer.**

```bash
python -m pip install -r requirements.txt "torch>=2.2"
python ml/prepare_data.py --holdout F
python ml/train.py --epochs 300
python ml/infer.py --case F
```

The demonstration trains on five stored cases and holds one out. Inference applies the predicted update and clips the sound speed to 1,470–1,650 m/s. It does not calculate pressure data, a new gradient or an FWI step. This clean-room demonstration does not reproduce the research checkpoint or the reported six-case results. See [ML training and inference](ml/README.md) for the file format.

## How much does the result vary across phantoms?

We kept all six procedural phantoms. The first-band reduction in RMSE ranged from **6.7% to 51.6%** with the same frozen network replica. All six experiments used simulated observations without added noise.

![First-band updates and reconstructions for all six phantoms](figures/comparison.png)

| Case | Initial | One FWI step | One N1-aug update | Gain |
|---|---:|---:|---:|---:|
| [A](figures/A.png) | 21.19 | 19.51 | 9.45 | 51.56% |
| [B](figures/B.png) | 18.99 | 13.65 | 12.73 | 6.74% |
| [C](figures/C.png) | 19.49 | 16.64 | 10.05 | 39.65% |
| [D](figures/D.png) | 18.94 | 12.23 | 11.38 | 6.97% |
| [E](figures/E.png) | 18.23 | 13.19 | 11.76 | 10.85% |
| [F](figures/F.png) | 17.71 | 14.24 | 10.62 | 25.46% |

The contrast between A and B illustrates a limitation of this comparison. Within 40 mm of the center, the FWI step reaches the lower speed bound of 1,470 m/s on 95.8% of pixels in A and 3.6% in B. The first step is a particularly weak baseline on A. These six examples cannot establish generalization to clinical data or an average improvement on unseen anatomies.

## Does the advantage persist through the inversion?

Only phantom A completed all four frequency bands. Final RMSE was **10.29 m/s** for conventional FWI, **9.71 m/s** for regularized FWI and **6.83 m/s** averaged across three learned replicas. Most of the improvement came from the skin. Outside the skin, two replicas had slightly higher relative error than regularized FWI. The learned runs also used different iteration budgets, so this comparison includes the stopping policy.

## Reproduce the figures

Use Python 3.10 or newer in the repository root.

```bash
python -m pip install -r requirements.txt
python rebuild.py
```

The script regenerates the six phantoms, checks their first-band references and masks, and rebuilds the figures and [first-band](scores.csv) and [multiband](C_bands.csv) scores from saved arrays. For Colab, open [gallery.ipynb](gallery.ipynb) and upload a ZIP of this repository when prompted.

**What runs locally?** The ML-only scripts train and infer from precomputed arrays. They do not include a wave solver or an FWI optimizer. Main figures use archived outputs from the research solver and trained N1-aug network. Repeating those simulations and predictions requires private software and checkpoints. See [Methods](METHODS.md) for the protocol and data format.

### Additional experiments

- [Full inversion and last-band convergence](multiscale/synthetic_fwi.png)
- [First update in each band](multiscale/first_update.png)
- [Gradients recomputed after the two updates](multiscale/g1_gradients.png)
- [Earlier Helmholtz experiments](pilots/README.md), including all 16 toy test cases and one transfer example. The toy example can be trained from scratch.

```bash
python multiscale/figure.py
python multiscale/plot_start.py
python multiscale/plot_gradients.py
python pilots/replay.py
```
