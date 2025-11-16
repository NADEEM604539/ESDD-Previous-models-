import os
import torch
from torch.utils.data import DataLoader
from datasets.sound_dataset import get_dataloaders
from models.baseline_cnn import BaselineCNN
from training.train_utils import set_seed, train_model, get_device

# -----------------------------
# Configuration
# -----------------------------
BATCH_SIZE = 16
EPOCHS = 20
LEARNING_RATE = 1e-3
CHECKPOINT_PATH = "saved_models/model1_cnn.pth"
PLOTS_DIR = "plots/model1"

# Ensure plot directory exists
os.makedirs(PLOTS_DIR, exist_ok=True)

# -----------------------------
# Reproducibility
# -----------------------------
set_seed(42)

# -----------------------------
# Load data
# -----------------------------
train_loader, val_loader, test_loader = get_dataloaders(batch_size=BATCH_SIZE, data_dir="ml/data")

# -----------------------------
# Model
# -----------------------------
device = get_device()
model = BaselineCNN(n_mfcc=40).to(device)

# -----------------------------
# Train and save everything
# -----------------------------
trained_model = train_model(
    model=model,
    train_loader=train_loader,
    val_loader=val_loader,
    test_loader=test_loader,
    epochs=EPOCHS,
    lr=LEARNING_RATE,
    checkpoint_path=CHECKPOINT_PATH,
    plots_dir=PLOTS_DIR,
    device=device
)

print("Training complete. All plots and confusion matrix saved in", PLOTS_DIR)
