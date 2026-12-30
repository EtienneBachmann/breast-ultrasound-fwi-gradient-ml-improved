# Earlier Helmholtz experiments

These experiments preceded the first-band comparison. They use a blurred version of the known phantom as the initial estimate. Compare scores only within each experiment.

- [80 × 80 example 0](toy80_00.png). The demonstration U-Net was trained for 20 epochs on 48 generated examples. All 16 remaining examples are included. A scalar gradient step was fitted to the training set. Pressure observations were simulated at 45 and 60 kHz. The target is Gaussian-smoothed.
- [256 × 256 transfer example](transfer256_00.png). A frozen network was used with a reduced 363–420 kHz band and a centered log-amplitude descriptor. The scalar step was fitted directly to this target, so it is an oracle comparator. This exploratory setup differs from the training conditions.

Run `python pilots/replay.py` from the repository root to regenerate the images and [all 17 rows](pilot_metrics.csv). In acoustic_fields.npz, step and pred store increments. In hr_fast.npz, scaled and pred store updated models.

## Optional training demo

From this directory, install the root requirements and PyTorch, then run the small 80 × 80 training example.

```bash
python -m pip install -r ../requirements.txt "torch>=2.2"
python acoustic_demo.py
```

This recomputes the forward and adjoint fields, trains a small reference model and produces assets/acoustic_demo.png for the first test sample. It uses CPU and fixed seeds. Floating-point results can vary with versions. The study checkpoints are separate.
