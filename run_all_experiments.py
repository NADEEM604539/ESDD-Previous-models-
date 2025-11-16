# run_all_experiments.py
import os
import torch
from datasets.sound_dataset import get_dataloaders
from models.baseline_cnn import BaselineCNN
from models.baseline_lstm import BaselineLSTM
from models.proposed_model_A import ProposedModelA
from models.proposed_model_B import ProposedModelB
from training.train_utils import set_seed, train_model, get_device
from evaluation.evaluate import evaluate_model_on_test
from evaluation.save_plots import save_training_curves

# -----------------------------
# Configuration
# -----------------------------
BATCH_SIZE = 16
EPOCHS = 20
LEARNING_RATE = 1e-3
DATA_DIR = "ml/data"
SAVED_MODELS_DIR = "ml/saved_models"
PLOTS_DIR_BASE = "ml/plots"
RESULTS_DIR = "ml/results"

set_seed(42)
device = get_device()

# -----------------------------
# Load data
# -----------------------------
train_loader, val_loader, test_loader = get_dataloaders(batch_size=BATCH_SIZE, data_dir=DATA_DIR)

# -----------------------------
# Define all models
# -----------------------------
models_info = [
    {"name": "model1_cnn", "model": BaselineCNN(n_mfcc=40)},
    {"name": "model2_lstm", "model": BaselineLSTM(n_features=40)},
    {"name": "model3_proposedA", "model": ProposedModelA(n_mfcc=40)},
    {"name": "model4_proposedB", "model": ProposedModelB(n_mfcc=40)},
]

# -----------------------------
# Train all models
# -----------------------------
for info in models_info:
    name = info["name"]
    model = info["model"].to(device)

    checkpoint_path = os.path.join(SAVED_MODELS_DIR, f"{name}.pth")
    plots_dir = os.path.join(PLOTS_DIR_BASE, name)
    os.makedirs(plots_dir, exist_ok=True)
    os.makedirs(SAVED_MODELS_DIR, exist_ok=True)
    os.makedirs(RESULTS_DIR, exist_ok=True)

    print(f"\n===== Training {name} =====")

    # Train the model
    trained_model, train_losses, train_accuracies, val_losses, val_accuracies = train_model(
        model, train_loader, val_loader,
        epochs=EPOCHS, lr=LEARNING_RATE,
        checkpoint_path=checkpoint_path, device=device
    )

    # Save training curves
    save_training_curves(
        train_losses, train_accuracies,
        os.path.join(plots_dir, "loss.pdf"),
        os.path.join(plots_dir, "accuracy.pdf")
    )

    # Evaluate on test set
    metrics_json_path = os.path.join(RESULTS_DIR, f"{name}_results.json")
    confusion_path = os.path.join(plots_dir, "confusion_matrix.pdf")
    metrics = evaluate_model_on_test(trained_model, test_loader, metrics_json_path, confusion_path, device=device)

    print(f"{name} complete. Plots and metrics saved.\n")
