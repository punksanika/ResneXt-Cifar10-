# ResNeXt on CIFAR-10

A compact ResNeXt network built from **4 ResNeXt bottleneck blocks** (cardinality 8, grouped 3×3 convolutions) plus a classification head, trained on CIFAR-10.

## Model (`model.py`)

| Part | Details | Output |
|---|---|---|
| Stem | 3×3 conv (32) + BN + ReLU | 32×32×32 |
| Stage 1 | 2 × ResNeXt bottleneck, stride 1 | 64×32×32 |
| Stage 2 | 1 × ResNeXt bottleneck, stride 2 | 128×16×16 |
| Stage 3 | 1 × ResNeXt bottleneck, stride 2 | 256×8×8 |
| Head | Global average pooling → Linear(256, 10) | 10 logits |

Each bottleneck is 1×1 conv → 3×3 grouped conv (groups = 8) → 1×1 conv, with BatchNorm, ReLU and a residual shortcut (1×1 projection when the shape changes).

## Dataset (`dataset.py`)

CIFAR-10 is loaded from local folders with `torchvision.datasets.ImageFolder`. It is **not** downloaded through `torchvision.datasets.CIFAR10`.

```
cifar10/training/<class>/*.png   # 50,000 images
cifar10/test/<class>/*.png       # 10,000 images
```

To speed things up, each image is decoded once and the whole dataset is kept on the GPU. Training uses random crop (padding 4) and horizontal flip augmentation.

## Experiments (`compare_experiments.py`)

| Setting | Values |
|---|---|
| Learning rates | 1e-3, 1e-5 |
| Optimizers | SGD (no momentum), SGD + momentum 0.9, Adam |
| Epochs | 60 per experiment (see note) |
| Batch size | 128 |
| Weight decay | 5e-4 |
| Loss | Cross-entropy |

That gives 6 experiments. Each one trains on the training folder and is evaluated on the test folder after every epoch.

> **Note on epochs:** the assignment asks for 150 epochs. The 6 runs were trained on an Apple M4 laptop (MPS) at about 30 s per epoch, so 6 × 150 epochs (about 7.5 h) did not fit before the deadline, and 60 epochs per experiment were used. The code supports the full schedule: `python compare_experiments.py --epochs 150`.

## How to run

```bash
pip install torch torchvision matplotlib numpy pillow

# all 6 experiments (two parallel streams), then plots
bash run_all.sh 60          # or: python compare_experiments.py --epochs 150

# plots + summary table only
python plot_results.py

# evaluate a trained model on the test set
python evaluate.py results/checkpoints/Adam_lr_1e-03_final.pth

# predict a single image
python predict.py some_image.png results/checkpoints/Adam_lr_1e-03_final.pth
```

Training resumes automatically if interrupted (`results/checkpoints/<name>_last.pth`).

## Outputs

- `results/logs/<experiment>.csv`: per-epoch train/test loss and accuracy
- `results/summary.csv`, `results/summary.md`: final comparison table
- `results/plots/`: train/test accuracy and loss curves for all 6 experiments
- `results/checkpoints/<experiment>_final.pth`: trained models

## Results

See `results/summary.md` and `results/plots/` (filled in after training).
