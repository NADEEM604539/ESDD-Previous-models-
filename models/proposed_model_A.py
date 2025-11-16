import torch
import torch.nn as nn
import torch.nn.functional as F

class ProposedModelA(nn.Module):
    """
    Improved CNN model with additional layers and regularization.
    Designed for MFCC input.
    """

    def __init__(self, n_mfcc=40, num_classes=2):
        super(ProposedModelA, self).__init__()

        # Convolutional blocks
        self.conv1 = nn.Conv2d(1, 32, kernel_size=(3,3), padding=1)
        self.bn1 = nn.BatchNorm2d(32)
        self.conv2 = nn.Conv2d(32, 64, kernel_size=(3,3), padding=1)
        self.bn2 = nn.BatchNorm2d(64)
        self.pool = nn.MaxPool2d((2,2))
        self.dropout = nn.Dropout(0.4)

        self.conv3 = nn.Conv2d(64, 128, kernel_size=(3,3), padding=1)
        self.bn3 = nn.BatchNorm2d(128)
        self.adaptive_pool = nn.AdaptiveMaxPool2d((4,4))

        # Fully connected layers
        self.fc1 = nn.Linear(128*4*4, 256)
        self.fc2 = nn.Linear(256, num_classes)

    def forward(self, x):
        """
        x: (batch_size, n_mfcc, time_frames)
        """

        x = x.unsqueeze(1)  # Add channel dimension: (batch, 1, n_mfcc, time)

        # Conv block 1
        x = F.relu(self.bn1(self.conv1(x)))
        x = self.pool(x)

        # Conv block 2
        x = F.relu(self.bn2(self.conv2(x)))
        x = self.pool(x)
        x = self.dropout(x)

        # Conv block 3
        x = F.relu(self.bn3(self.conv3(x)))
        x = self.adaptive_pool(x)
        x = self.dropout(x)

        # Flatten and fully connected
        x = x.view(x.size(0), -1)
        x = F.relu(self.fc1(x))
        x = self.dropout(x)
        x = self.fc2(x)

        return x


# -----------------------------
# TESTING SCRIPT
# -----------------------------
if __name__ == "__main__":
    batch_size = 4
    n_mfcc = 40
    time_frames = 130
    dummy_input = torch.randn(batch_size, n_mfcc, time_frames)

    model = ProposedModelA(n_mfcc=n_mfcc)
    outputs = model(dummy_input)
    print("Output shape:", outputs.shape)
    # Expected: (4, 2)
