# train_model2_lstm.py
import os
import torch
from datasets.sound_dataset import get_dataloaders
from models.baseline_lstm import BaselineLSTM
from training.train_utils import set_seed, train_model, get_device
from evaluation.evaluate import evaluate_model_on_test
from evaluation.save_plots import save_training_curves, save_confusion_matrix

# -----------------------------
# Configuration
# -----------------------------
BATCH_SIZE = 16
EPOCHS = 20
LEARNING_RATE = 1e-3
CHECKPOINT_PATH = "ml/saved_models/model2_lstm.pth"
PLOTS_DIR = "ml/plots/model2_lstm"
RESULTS_DIR = "ml/results"

# Ensure directories exist
os.makedirs(PLOTS_DIR, exist_ok=True)
os.makedirs(os.path.dirname(CHECKPOINT_PATH), exist_ok=True)
os.makedirs(RESULTS_DIR, exist_ok=True)

set_seed(42)

# -----------------------------
# Load data
# -----------------------------
train_loader, val_loader, test_loader = get_dataloaders(batch_size=BATCH_SIZE, data_dir="ml/data")

# -----------------------------
# Model
# -----------------------------
device = get_device()
model = BaselineLSTM(n_features=64).to(device)

# -----------------------------
# Train model and track metrics
# -----------------------------
trained_model, train_losses, train_accuracies, val_losses, val_accuracies = train_model(
    model,
    train_loader,
    val_loader,
    epochs=EPOCHS,
    lr=LEARNING_RATE,
    checkpoint_path=CHECKPOINT_PATH,
    device=device
)

# -----------------------------
# Save training curves
# -----------------------------
save_training_curves(
    train_losses,
    train_accuracies,
    os.path.join(PLOTS_DIR, "loss.pdf"),
    os.path.join(PLOTS_DIR, "accuracy.pdf")
)

# -----------------------------
# Evaluate on test set & save confusion matrix
# -----------------------------
metrics_json_path = os.path.join(RESULTS_DIR, "model2_lstm_results.json")
confusion_path = os.path.join(PLOTS_DIR, "confusion_matrix.pdf")
metrics = evaluate_model_on_test(trained_model, test_loader, metrics_json_path, confusion_path, device=device)

print("Model2 LSTM training complete. Plots and metrics saved.")
