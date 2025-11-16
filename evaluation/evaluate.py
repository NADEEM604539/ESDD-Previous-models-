# evaluation/evaluate.py
import torch
import json
import os
import numpy as np
from evaluation.metrics import compute_metrics
from evaluation.save_plots import save_confusion_matrix
from training.train_utils import get_device

def evaluate_model_on_test(model, test_loader, save_results_path, save_confusion_path, device=None):
    """
    Evaluate a trained model on test data, save metrics JSON & confusion matrix PDF
    """
    if device is None:
        device = get_device()

    model.to(device)
    model.eval()

    y_true = []
    y_pred = []

    with torch.no_grad():
        for X, y in test_loader:
            X, y = X.to(device), y.to(device)
            outputs = model(X)
            _, predicted = torch.max(outputs, 1)
            y_true.extend(y.cpu().numpy())
            y_pred.extend(predicted.cpu().numpy())

    # Compute metrics
    metrics = compute_metrics(y_true, y_pred)

    # Save JSON results
    os.makedirs(os.path.dirname(save_results_path), exist_ok=True)
    with open(save_results_path, "w") as f:
        json.dump({k: (v.tolist() if isinstance(v, (torch.Tensor, np.ndarray)) else v) for k,v in metrics.items()}, f, indent=4)
    print(f"Saved metrics to {save_results_path}")

    # Save confusion matrix plot
    os.makedirs(os.path.dirname(save_confusion_path), exist_ok=True)
    save_confusion_matrix(metrics["confusion_matrix"], save_confusion_path)
    print(f"Saved confusion matrix plot to: {save_confusion_path}")

    return metrics
