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
| Epochs | 75 per experiment (see note) |
| Batch size | 128 |
| Weight decay | 5e-4 |
| Loss | Cross-entropy |

That gives 6 experiments. Each one trains on the training folder and is evaluated on the test folder after every epoch.

> **Note on epochs:** the assignment asks for 150 epochs. The 6 runs were trained on an Apple M4 laptop (MPS) at about 30 s per epoch, so 6 × 150 epochs (about 7.5 h) did not fit before the deadline, and 75 epochs per experiment were used. The code supports the full schedule: `python compare_experiments.py --epochs 150`.

## How to run

```bash
pip install torch torchvision matplotlib numpy pillow

# all 6 experiments (two parallel streams), then plots
bash run_all.sh 75          # or: python compare_experiments.py --epochs 150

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

## Results (75 epochs)

| Optimizer | LR | Epochs | Final Train Acc (%) | Final Test Acc (%) | Best Test Acc (%) (epoch) | Final Test Loss |
|---|---|---|---|---|---|---|
| SGD | 0.001 | 75 | 49.07 | 39.67 | 48.56 (73) | 1.7290 |
| SGD_momentum | 0.001 | 75 | 70.20 | 60.16 | 67.79 (73) | 1.2268 |
| Adam | 0.001 | 75 | 79.47 | 73.23 | 75.55 (58) | 0.7920 |
| SGD | 1e-05 | 75 | 14.36 | 15.87 | 15.87 (75) | 2.2634 |
| SGD_momentum | 1e-05 | 75 | 27.84 | 29.01 | 29.01 (75) | 1.9452 |
| Adam | 1e-05 | 75 | 52.52 | 52.24 | 52.24 (75) | 1.3365 |

![Test accuracy](results/plots/test_accuracy.png)
![Training accuracy](results/plots/train_accuracy.png)
![Training loss](results/plots/train_loss.png)
![Test loss](results/plots/test_loss.png)

**Observations**
- **Adam at lr 1e-3** gave the best test accuracy (73.2% final, 75.6% best).
- **Momentum helps SGD a lot:** at lr 1e-3, SGD with momentum reached 60.2% vs 39.7% for plain SGD.
- **lr 1e-5 is too small for 75 epochs:** all three optimizers learn slowly (SGD 15.9%, SGD with momentum 29.0%, Adam 52.2%) and are still improving at the last epoch.
- Because Adam adapts its step size per parameter, it is the least affected by the small learning rate.
- At lr 1e-3 the test accuracy fluctuates between epochs (a constant learning rate, no schedule), so the best epoch is reported as well as the final one.
