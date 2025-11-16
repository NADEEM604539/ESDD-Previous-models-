import torch
import torch.nn as nn
import torch.nn.functional as F

class ProposedModelB(nn.Module):
    """
    CNN + LSTM hybrid model for audio deepfake detection.
    CNN extracts spatial features from MFCCs.
    LSTM models temporal dependencies.
    """

    def __init__(self, n_mfcc=40, hidden_size=128, num_layers=1, num_classes=2, dropout=0.3):
        super(ProposedModelB, self).__init__()

        # CNN for feature extraction
        self.conv1 = nn.Conv2d(1, 32, kernel_size=(3,3), padding=1)
        self.bn1 = nn.BatchNorm2d(32)
        self.pool = nn.MaxPool2d((2,2))

        self.conv2 = nn.Conv2d(32, 64, kernel_size=(3,3), padding=1)
        self.bn2 = nn.BatchNorm2d(64)
        self.adaptive_pool = nn.AdaptiveMaxPool2d((n_mfcc//2, None))  # preserve time frames

        # LSTM params
        self.hidden_size = hidden_size
        self.num_layers = num_layers
        self.dropout = dropout
        self.num_classes = num_classes

        # Fully connected layers (after LSTM)
        self.fc1 = nn.Linear(hidden_size*2, 64)
        self.fc2 = nn.Linear(64, num_classes)
        self.dropout_layer = nn.Dropout(dropout)

        # Placeholder for LSTM, will initialize dynamically in forward
        self.lstm = None

    def forward(self, x):
        """
        x: (batch_size, n_mfcc, time_frames)
        """

        batch_size, n_mfcc, time_frames = x.shape

        # Add channel for CNN
        x = x.unsqueeze(1)  # (batch, 1, n_mfcc, time_frames)

        # CNN
        x = F.relu(self.bn1(self.conv1(x)))
        x = self.pool(x)
        x = F.relu(self.bn2(self.conv2(x)))
        x = self.adaptive_pool(x)  # (batch, channels, n_mfcc/2, time_frames)

        # Prepare for LSTM: flatten frequency dimension
        x = x.permute(0, 3, 1, 2)  # (batch, time, channels, freq)
        seq_len = x.size(1)
        input_size = x.size(2) * x.size(3)  # channels * freq
        x = x.flatten(2)  # (batch, seq_len, input_size)

        # Initialize LSTM dynamically if not already
        if self.lstm is None:
            self.lstm = nn.LSTM(
                input_size=input_size,
                hidden_size=self.hidden_size,
                num_layers=self.num_layers,
                batch_first=True,
                bidirectional=True
            )

        # LSTM
        out, (h_n, c_n) = self.lstm(x)

        # Take last time step hidden states
        last_hidden = torch.cat((h_n[-2], h_n[-1]), dim=1)  # bidirectional

        # Fully connected
        x = F.relu(self.fc1(last_hidden))
        x = self.dropout_layer(x)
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

    model = ProposedModelB(n_mfcc=n_mfcc)
    outputs = model(dummy_input)
    print("Output shape:", outputs.shape)
    # Expected: (4, 2)
