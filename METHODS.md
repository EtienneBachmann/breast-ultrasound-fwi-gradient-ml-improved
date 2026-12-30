# Reproducing the comparisons

## Main experiment

Each procedural phantom covers 240 × 240 mm. The code in [phantoms.py](phantoms.py) defines the geometry, random seed, texture and velocity assignments. Water and fat are fixed at 1,500 and 1,470 m/s. Labels 0–3 denote water, fat, glandular tissue and skin. A warped ellipse encloses a skin layer. Three Gaussian random fields with different correlation lengths determine the internal tissue pattern.

The acquisition uses a 480 × 480 forward grid, 100 point sources and 100 receivers interleaved on a 100 mm radius ring. Each source emits a 300 kHz Ricker pulse. The forward solver uses a 40 ns time step. We filter and resample the pressure traces to 2,000 samples at 0.5 µs. The comparison uses simulated data without added noise, with constant density and no attenuation.

The first frequency group spans approximately 91–181 kHz on a 64 × 64 grid. Each pair uses a homogeneous 1,500 m/s initial model, the same observations, complex logarithmic misfit, and source encoding seed 8002. One conventional FWI iteration uses the study's L-BFGS workflow. The frozen N1-aug replica 0 receives the model, first physical gradient, spatial coordinates, descriptors and mask. Its predicted update is added to the starting model and bounded to 1,470–1,650 m/s. No subsequent optimization enters the six-case comparison.

For A the stored initial gradient comes from a separate evaluation with the same encoding. Its immediate network prediction matched the archived model. B–F use the gradient recorded during the first FWI iteration.

## Data and metrics

Each NumPy archive in data/ contains the following arrays.

| Field | Meaning |
|---|---|
| maps | Four 64 × 64 speed maps in m/s, ordered as start, FWI, network, reference |
| gradient | Initial masked solver kernel in its native sign convention and arbitrary units |
| roi | Boolean evaluation mask |
| seed | Source encoding seed |

The coarse reference is the reciprocal of the area-weighted mean slowness. The ROI contains cells with at least half their area inside the rasterized 84 mm disk. The replay script regenerates both from the phantom and checks them against the archive before plotting. It computes the square root of the mean squared pixel error inside the ROI. Relative gain is 100 × (FWI RMSE − ML RMSE) / FWI RMSE. Negative values favor FWI.

The first two columns of speed changes in the gallery show the actual bounded increments. The gradient has its own scale, normalized by its ROI RMS. Figures crop the central 180 mm and use fixed ranges across cases. Out-of-range colors saturate. Metrics use the stored values without display clipping.

## Scope

A was built first. B was designed after inspecting the large advantage in A and the widespread lower-bound saturation in its FWI model. C–F were specified together before inspecting their outputs. A and C share one pair of tissue speeds, B and D another, E and F a third. Shapes and texture also change, so this design cannot isolate the effect of skin contrast. These examples are illustrative. They do not support a population estimate, a clinical conclusion or a speedup claim.

The full multiscale evaluation of A uses a separate 768 × 768 acquisition for the last band and a 640 × 640 final model. It compares standard and regularized FWI with three learned replicas. Both baselines use 20 iterations per band. The learned policy selects 15, 29, 38 and 20 updates, including the network calls. The first-step diagnostic for groups 2–4 restarts FWI from the learned trajectory's input. No other phantom has a four-band result here.

## Phantom C at higher resolution

We selected C after reviewing the first-band examples. From water, the frozen policy took 15 updates in group 1 and 29 in group 2, including one initial network call per band. The previous band's selected state was bilinearly transferred to the next grid. At each band entry a fresh FWI iteration supplied both the conventional result and the gradient passed to N1-aug replica 0. Both alternatives start from the same model, which already includes earlier learned updates. Only the first step of group 3 was evaluated. Each band uses its own reference grid. Compare errors within bands. Both change maps use the same inverse hyperbolic sine normalization (linear width 3 m/s, limits ±100 m/s). Run python rebuild.py to regenerate the combined figure, individual G2 and G3 plots and C_bands.csv from saved fields.

The combined figure uses C_g1.npz from the same run as G2 and G3. The separate six-case gallery retains the original C.npz. The G1 learned RMSE differs by less than 0.001 m/s between these runs.

### Gradients after the first update

For each group on C, we ran the solver again on both updated models using the same observations and encoding seed 8002. In data/C_post.npz, g1, g2 and g3 each store two signed kernels in the order FWI, N1-aug. Each pair shares the initial gradient RMS in that group's ROI as its denominator. The linear display saturates at ±3. Speed increments use a separate inverse hyperbolic sine scale.

The complex logarithmic misfit after the FWI and learned updates respectively was 22.36 and 19.92 for G1, 12.06 and 14.19 for G2, and 17.45 and 16.15 for G3. These are solver outputs for the fixed encoding. Compare them within a band.

## ML code included in this repository

The `ml/` directory contains a clean-room U-Net, a training loop and an inference script. `prepare_data.py` adapts archived model, gradient and reference fields into ten input channels and a supervised speed-update target. These gradients are precomputed outputs from the private research solver. No forward simulator, adjoint solver, L-BFGS optimizer or research checkpoint is included. Training this reference model is a software demonstration, not a reproduction of the research training run.

## ML code included in this repository

The `ml/` directory contains a clean-room U-Net, a training loop and an inference script. `prepare_data.py` adapts archived model, gradient and reference fields into ten input channels and a supervised speed-update target. These gradients are precomputed outputs from the private research solver. No forward simulator, adjoint solver, L-BFGS optimizer or research checkpoint is included. Training this reference model is a software demonstration, not a reproduction of the research training run.
