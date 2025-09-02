
# training_logger_utils.py

import csv
import os

class LossLogger:
    def __init__(self, csv_path):
        self.csv_path = csv_path
        self.fieldnames = ["epoch", "valence_loss", "arousal_loss", "genre_loss", "total_loss"]
        if not os.path.exists(csv_path):
            with open(csv_path, mode='w', newline='') as f:
                writer = csv.DictWriter(f, fieldnames=self.fieldnames)
                writer.writeheader()

    def log(self, epoch, valence_loss, arousal_loss, genre_loss):
        total = valence_loss + arousal_loss + genre_loss
        with open(self.csv_path, mode='a', newline='') as f:
            writer = csv.DictWriter(f, fieldnames=self.fieldnames)
            writer.writerow({
                "epoch": epoch,
                "valence_loss": valence_loss,
                "arousal_loss": arousal_loss,
                "genre_loss": genre_loss,
                "total_loss": total
            })

import matplotlib.pyplot as plt
import pandas as pd

def plot_loss_curve(csv_path, save_path="src/training/logs/loss_curve.png"):
    df = pd.read_csv(csv_path)
    plt.figure(figsize=(10, 6))
    plt.plot(df["epoch"], df["valence_loss"], label="Valence Loss")
    plt.plot(df["epoch"], df["arousal_loss"], label="Arousal Loss")
    plt.plot(df["epoch"], df["genre_loss"], label="Genre Loss")
    plt.plot(df["epoch"], df["total_loss"], label="Total Loss", linewidth=2.5, linestyle='--')

    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.title("MLP Training Loss Curve")
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    plt.savefig(save_path)
    plt.close()