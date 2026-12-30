# ML-only training and inference

This folder trains and runs a clean-room reference U-Net from precomputed synthetic model, gradient and reference fields. It contains no acoustic solver, adjoint solver or FWI optimizer. The archived gradients were produced by the private research solver. Rebuilding those gradients is outside this example.

From the repository root:

    python -m pip install -r requirements.txt "torch>=2.2"
    python ml/prepare_data.py --holdout F
    python ml/train.py --epochs 300
    python ml/infer.py --case F

Training uses five stored synthetic cases and evaluates on the held-out sixth case. Inference applies the learned update and clips the resulting sound speed to 1470–1650 m/s. The command does not run a forward simulation, compute a new gradient or continue FWI.

This is a software demonstration using a small dataset. It is not the research training run and does not reproduce the reported six-case ML results. Research checkpoints and exact original training code are not included. `model.py` is a clean-room implementation of the described U-Net family. `prepare_data.py` maps stored fields into ten channels and a supervised model-update target. The gradient and target are archived inputs.
