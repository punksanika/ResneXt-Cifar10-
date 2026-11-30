
"""Create comparison plots and a summary table from results/logs/*.csv."""

import csv
import glob
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


RESULTS_DIR = os.environ.get("RESULTS_DIR", "results")
LOG_DIR = os.path.join(RESULTS_DIR, "logs")
PLOT_DIR = os.path.join(RESULTS_DIR, "plots")

ORDER = ["SGD", "SGD_momentum", "Adam"]
COLORS = {"SGD": "tab:blue", "SGD_momentum": "tab:orange", "Adam": "tab:green"}
STYLES = {"1e-03": "-", "1e-05": "--"}


def load_logs():
    runs = {}
    for path in sorted(glob.glob(os.path.join(LOG_DIR, "*.csv"))):
        with open(path) as f:
            rows = list(csv.DictReader(f))
        if rows:
            runs[os.path.basename(path)[:-4]] = rows
    return runs


def sort_key(name):
    opt, lr = name.rsplit("_lr_", 1)
    return (lr, ORDER.index(opt) if opt in ORDER else 99)


def plot_metric(runs, metric, ylabel, filename):
    plt.figure(figsize=(10, 6))
    for name in sorted(runs, key=sort_key):
        rows = runs[name]
        opt, lr = name.rsplit("_lr_", 1)
        plt.plot(
            [int(r["epoch"]) for r in rows],
            [float(r[metric]) for r in rows],
            color=COLORS.get(opt),
            linestyle=STYLES.get(lr, "-"),
            label=f"{opt}, lr={lr}",
        )
    plt.xlabel("Epoch")
    plt.ylabel(ylabel)
    plt.title(f"ResNeXt on CIFAR-10: {ylabel} vs Epoch")
    plt.grid(True, alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(PLOT_DIR, filename), dpi=200)
    plt.close()


def main():
    os.makedirs(PLOT_DIR, exist_ok=True)
    runs = load_logs()
    if not runs:
        raise SystemExit("No logs found in results/logs/")

    plot_metric(runs, "train_accuracy", "Training Accuracy (%)", "train_accuracy.png")
    plot_metric(runs, "test_accuracy", "Test Accuracy (%)", "test_accuracy.png")
    plot_metric(runs, "train_loss", "Training Loss", "train_loss.png")
    plot_metric(runs, "test_loss", "Test Loss", "test_loss.png")

    summary = []
    for name in sorted(runs, key=sort_key):
        rows = runs[name]
        last = rows[-1]
        best = max(rows, key=lambda r: float(r["test_accuracy"]))
        summary.append({
            "experiment": name,
            "optimizer": last["optimizer"],
            "learning_rate": last["learning_rate"],
            "epochs": last["epoch"],
            "final_train_accuracy": last["train_accuracy"],
            "final_test_accuracy": last["test_accuracy"],
            "best_test_accuracy": best["test_accuracy"],
            "best_epoch": best["epoch"],
            "final_train_loss": last["train_loss"],
            "final_test_loss": last["test_loss"],
            "total_time_minutes": round(
                sum(float(r["epoch_time_seconds"]) for r in rows) / 60, 1
            ),
        })

    with open(os.path.join(RESULTS_DIR, "summary.csv"), "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=summary[0].keys())
        writer.writeheader()
        writer.writerows(summary)

    lines = [
        "| Optimizer | LR | Epochs | Final Train Acc (%) | Final Test Acc (%) | Best Test Acc (%) (epoch) | Final Test Loss |",
        "|---|---|---|---|---|---|---|",
    ]
    for s in summary:
        lines.append(
            f"| {s['optimizer']} | {s['learning_rate']} | {s['epochs']} | "
            f"{float(s['final_train_accuracy']):.2f} | {float(s['final_test_accuracy']):.2f} | "
            f"{float(s['best_test_accuracy']):.2f} ({s['best_epoch']}) | "
            f"{float(s['final_test_loss']):.4f} |"
        )
    table = "\n".join(lines)
    with open(os.path.join(RESULTS_DIR, "summary.md"), "w") as f:
        f.write(table + "\n")

    print(table)
    print(f"\nPlots saved in {PLOT_DIR}/, summary in {RESULTS_DIR}/summary.csv and summary.md")


if __name__ == "__main__":
    main()
