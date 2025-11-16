import torch
import torch.nn as nn
import torch.nn.functional as F

class BaselineCNN(nn.Module):
    """
    Simple CNN for audio deepfake detection.
    Input: MFCC features (n_mfcc x time_frames)
    Output: Binary classification (real=0, fake=1)
    """

    def __init__(self, n_mfcc=40, num_classes=2):
        super(BaselineCNN, self).__init__()

        # Conv layers
        self.conv1 = nn.Conv2d(1, 16, kernel_size=(3,3), padding=1)
        self.bn1 = nn.BatchNorm2d(16)
        self.pool1 = nn.MaxPool2d((2,2))

        self.conv2 = nn.Conv2d(16, 32, kernel_size=(3,3), padding=1)
        self.bn2 = nn.BatchNorm2d(32)
        self.pool2 = nn.MaxPool2d((2,2))

        self.conv3 = nn.Conv2d(32, 64, kernel_size=(3,3), padding=1)
        self.bn3 = nn.BatchNorm2d(64)
        self.pool3 = nn.AdaptiveMaxPool2d((4,4))  # fixed output size

        # Fully connected
        self.fc1 = nn.Linear(64*4*4, 128)
        self.dropout = nn.Dropout(0.3)
        self.fc2 = nn.Linear(128, num_classes)

    def forward(self, x):
        """
        x shape: (batch_size, n_mfcc, time_frames)
        Add channel dimension for Conv2d
        """

        x = x.unsqueeze(1)  # (batch_size, 1, n_mfcc, time_frames)

        x = self.pool1(F.relu(self.bn1(self.conv1(x))))
        x = self.pool2(F.relu(self.bn2(self.conv2(x))))
        x = self.pool3(F.relu(self.bn3(self.conv3(x))))

        x = x.view(x.size(0), -1)  # flatten
        x = F.relu(self.fc1(x))
        x = self.dropout(x)
        x = self.fc2(x)

        return x


# -----------------------------
# TESTING SCRIPT
# -----------------------------
if __name__ == "__main__":
    # Test with dummy data
    batch_size = 4
    n_mfcc = 40
    time_frames = 130  # example length
    dummy_input = torch.randn(batch_size, n_mfcc, time_frames)

    model = BaselineCNN(n_mfcc=n_mfcc)
    outputs = model(dummy_input)

    print("Output shape:", outputs.shape)
    # Expected: (4, 2)
