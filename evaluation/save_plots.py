import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns

# -----------------------------
# Save training curves (loss & accuracy)
# -----------------------------
def save_training_curves(train_losses, train_accuracies, loss_path, acc_path):
    """
    train_losses: list of training losses per epoch
    train_accuracies: list of training accuracies per epoch
    loss_path: file path to save loss PDF
    acc_path: file path to save accuracy PDF
    """
    # Loss curve
    plt.figure(figsize=(6,4))
    plt.plot(train_losses, label="Train Loss", color="blue")
    plt.title("Training Loss")
    plt.xlabel("Epochs")
    plt.ylabel("Loss")
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    plt.savefig(loss_path)
    plt.close()
    print(f"Loss plot saved at: {loss_path}")

    # Accuracy curve
    plt.figure(figsize=(6,4))
    plt.plot(train_accuracies, label="Train Accuracy", color="green")
    plt.title("Training Accuracy")
    plt.xlabel("Epochs")
    plt.ylabel("Accuracy")
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    plt.savefig(acc_path)
    plt.close()
    print(f"Accuracy plot saved at: {acc_path}")


# -----------------------------
# Save confusion matrix
# -----------------------------
def save_confusion_matrix(conf_matrix, path, class_labels=[0, 1]):
    """
    conf_matrix: 2x2 confusion matrix (list or np.array)
    path: file path to save confusion matrix PDF
    class_labels: labels for the axes
    """
    conf_matrix = np.array(conf_matrix)
    plt.figure(figsize=(5,4))
    sns.heatmap(conf_matrix, annot=True, fmt='d', cmap='Blues',
                xticklabels=class_labels, yticklabels=class_labels)
    plt.xlabel("Predicted")
    plt.ylabel("Actual")
    plt.title("Confusion Matrix")
    plt.tight_layout()
    plt.savefig(path)
    plt.close()
    print(f"Confusion matrix saved at: {path}")
