
"""
ResNeXt (3-4 bottleneck blocks + classification head) on CIFAR-10.

Experiment grid required by the assignment:
    Learning rates : 1e-3, 1e-5
    Optimizers     : SGD (no momentum), SGD with momentum (0.9), Adam
    -> 6 experiments

Usage:
    python compare_experiments.py                       # all 6 experiments
    python compare_experiments.py --epochs 60
    python compare_experiments.py --only SGD_lr_1e-03,Adam_lr_1e-05

Each experiment writes after EVERY epoch:
    results/logs/<name>.csv                 per-epoch metrics
    results/checkpoints/<name>_last.pth     resumable checkpoint
so an interrupted run can be restarted and continues where it stopped.
Final model: results/checkpoints/<name>_final.pth
Plots / summary: run plot_results.py
"""

import argparse
import csv
import os
import time

import torch
import torch.nn as nn
import torch.optim as optim

from dataset import (
    train_dataset,
    test_dataset,
    imagefolder_to_tensors,
    iterate_batches,
)
from model import ResNeXtCIFAR10


# ==========================================
# 1. EXPERIMENT SETTINGS
# ==========================================

# The assignment asks for 150 epochs per experiment. Because of the
# compute/time budget on an Apple M4 laptop, the reported runs use
# 75 epochs (pass --epochs 150 to run the full schedule).
DEFAULT_EPOCHS = 75
BATCH_SIZE = 128
WEIGHT_DECAY = 5e-4
MOMENTUM = 0.9
CARDINALITY = 8
SEED = 42

LEARNING_RATES = [1e-3, 1e-5]
OPTIMIZERS = ["SGD", "SGD_momentum", "Adam"]

EXPERIMENTS = [
    {"name": f"{opt}_lr_{lr:.0e}", "optimizer": opt, "lr": lr}
    for lr in LEARNING_RATES
    for opt in OPTIMIZERS
]

RESULTS_DIR = os.environ.get("RESULTS_DIR", "results")
LOG_DIR = os.path.join(RESULTS_DIR, "logs")
CKPT_DIR = os.path.join(RESULTS_DIR, "checkpoints")

CSV_FIELDS = [
    "experiment", "optimizer", "learning_rate", "epoch",
    "train_loss", "train_accuracy", "test_loss", "test_accuracy",
    "epoch_time_seconds",
]


def get_device():
    if torch.backends.mps.is_available():
        return torch.device("mps")
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def build_optimizer(name, params, lr):
    if name == "SGD":
        return optim.SGD(params, lr=lr, momentum=0.0, weight_decay=WEIGHT_DECAY)
    if name == "SGD_momentum":
        return optim.SGD(params, lr=lr, momentum=MOMENTUM, weight_decay=WEIGHT_DECAY)
    if name == "Adam":
        return optim.Adam(params, lr=lr, weight_decay=WEIGHT_DECAY)
    raise ValueError(f"Unknown optimizer: {name}")


# ==========================================
# 2. TRAIN / EVALUATE
# ==========================================

def train_one_epoch(model, data, criterion, optimizer):
    model.train()
    images_all, labels_all = data

    loss_sum = torch.zeros((), device=images_all.device)
    correct = torch.zeros((), device=images_all.device)
    total = 0

    for images, labels in iterate_batches(
        images_all, labels_all, BATCH_SIZE, shuffle=True, augment=True
    ):
        optimizer.zero_grad()
        outputs = model(images)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()

        loss_sum += loss.detach() * labels.size(0)
        correct += (outputs.argmax(dim=1) == labels).sum()
        total += labels.size(0)

    return loss_sum.item() / total, 100.0 * correct.item() / total


@torch.no_grad()
def evaluate_model(model, data, criterion):
    model.eval()
    images_all, labels_all = data

    loss_sum = torch.zeros((), device=images_all.device)
    correct = torch.zeros((), device=images_all.device)
    total = 0

    for images, labels in iterate_batches(images_all, labels_all, 500):
        outputs = model(images)
        loss_sum += criterion(outputs, labels) * labels.size(0)
        correct += (outputs.argmax(dim=1) == labels).sum()
        total += labels.size(0)

    return loss_sum.item() / total, 100.0 * correct.item() / total


# ==========================================
# 3. RUN ONE EXPERIMENT (RESUMABLE)
# ==========================================

def run_experiment(exp, epochs, train_data, test_data, device):
    name = exp["name"]
    log_path = os.path.join(LOG_DIR, f"{name}.csv")
    last_path = os.path.join(CKPT_DIR, f"{name}_last.pth")
    final_path = os.path.join(CKPT_DIR, f"{name}_final.pth")

    print("\n" + "=" * 70)
    print(f"Experiment: {name}  (optimizer={exp['optimizer']}, lr={exp['lr']})")
    print("=" * 70, flush=True)

    torch.manual_seed(SEED)
    model = ResNeXtCIFAR10(num_classes=10, cardinality=CARDINALITY).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = build_optimizer(exp["optimizer"], model.parameters(), exp["lr"])

    start_epoch = 1
    if os.path.exists(last_path) and os.path.exists(log_path):
        ckpt = torch.load(last_path, map_location=device, weights_only=False)
        model.load_state_dict(ckpt["model_state_dict"])
        optimizer.load_state_dict(ckpt["optimizer_state_dict"])
        start_epoch = ckpt["epoch"] + 1
        # Drop any log rows written after the checkpoint
        with open(log_path) as f:
            rows = [r for r in csv.DictReader(f) if int(r["epoch"]) <= ckpt["epoch"]]
        with open(log_path, "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=CSV_FIELDS)
            writer.writeheader()
            writer.writerows(rows)
        print(f"Resuming from epoch {start_epoch}", flush=True)
    else:
        with open(log_path, "w", newline="") as f:
            csv.DictWriter(f, fieldnames=CSV_FIELDS).writeheader()

    for epoch in range(start_epoch, epochs + 1):
        t0 = time.time()
        train_loss, train_acc = train_one_epoch(model, train_data, criterion, optimizer)
        test_loss, test_acc = evaluate_model(model, test_data, criterion)
        epoch_time = time.time() - t0

        row = {
            "experiment": name,
            "optimizer": exp["optimizer"],
            "learning_rate": exp["lr"],
            "epoch": epoch,
            "train_loss": round(train_loss, 6),
            "train_accuracy": round(train_acc, 4),
            "test_loss": round(test_loss, 6),
            "test_accuracy": round(test_acc, 4),
            "epoch_time_seconds": round(epoch_time, 2),
        }
        with open(log_path, "a", newline="") as f:
            csv.DictWriter(f, fieldnames=CSV_FIELDS).writerow(row)

        torch.save(
            {
                "model_state_dict": model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "epoch": epoch,
            },
            last_path,
        )

        print(
            f"[{name}] Epoch [{epoch}/{epochs}] | "
            f"Train Loss: {train_loss:.4f} | Train Acc: {train_acc:.2f}% | "
            f"Test Loss: {test_loss:.4f} | Test Acc: {test_acc:.2f}% | "
            f"{epoch_time:.1f}s",
            flush=True,
        )

    # Final checkpoint (same format as evaluate.py / predict.py expect)
    torch.save(
        {
            "model_state_dict": model.state_dict(),
            "class_names": train_dataset.classes,
            "class_to_idx": train_dataset.class_to_idx,
            "cardinality": CARDINALITY,
            "optimizer": exp["optimizer"],
            "learning_rate": exp["lr"],
            "epochs": epochs,
        },
        final_path,
    )
    if os.path.exists(last_path):
        os.remove(last_path)
    print(f"Saved {final_path}", flush=True)


# ==========================================
# 4. MAIN
# ==========================================

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=DEFAULT_EPOCHS)
    parser.add_argument(
        "--only", type=str, default="",
        help="Comma-separated experiment names to run (default: all). "
             "Available: " + ", ".join(e["name"] for e in EXPERIMENTS),
    )
    args = parser.parse_args()

    os.makedirs(LOG_DIR, exist_ok=True)
    os.makedirs(CKPT_DIR, exist_ok=True)

    selected = EXPERIMENTS
    if args.only:
        wanted = [s.strip() for s in args.only.split(",") if s.strip()]
        selected = [e for e in EXPERIMENTS if e["name"] in wanted]
        missing = set(wanted) - {e["name"] for e in selected}
        if missing:
            raise SystemExit(f"Unknown experiment(s): {missing}")

    device = get_device()
    print("Using device:", device)

    print("Loading CIFAR-10 from ImageFolder into memory...", flush=True)
    t0 = time.time()
    train_data = imagefolder_to_tensors(train_dataset, device)
    test_data = imagefolder_to_tensors(test_dataset, device)
    print(
        f"Loaded {len(train_dataset)} train / {len(test_dataset)} test images "
        f"in {time.time() - t0:.1f}s",
        flush=True,
    )

    for exp in selected:
        if os.path.exists(os.path.join(CKPT_DIR, f"{exp['name']}_final.pth")):
            print(f"Skipping {exp['name']} (already finished)")
            continue
        run_experiment(exp, args.epochs, train_data, test_data, device)

    print("\nDone. Run `python plot_results.py` to create plots and the summary table.")


if __name__ == "__main__":
    main()
