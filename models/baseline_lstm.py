import torch
import torch.nn as nn

class BaselineLSTM(nn.Module):
    """
    LSTM-based model for audio deepfake detection.
    Input: Mel-spectrogram or MFCC sequences (n_mels x time_frames)
    Output: Binary classification (real=0, fake=1)
    """

    def __init__(self, n_features=40, hidden_size=128, num_layers=2, num_classes=2, bidirectional=True, dropout=0.3):
        super(BaselineLSTM, self).__init__()

        self.n_features = n_features
        self.hidden_size = hidden_size
        self.num_layers = num_layers
        self.bidirectional = bidirectional
        self.num_directions = 2 if bidirectional else 1

        # LSTM layer
        self.lstm = nn.LSTM(
            input_size=n_features,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            bidirectional=bidirectional,
            dropout=dropout if num_layers > 1 else 0
        )

        # Fully connected layers
        self.fc1 = nn.Linear(hidden_size * self.num_directions, 64)
        self.dropout = nn.Dropout(dropout)
        self.fc2 = nn.Linear(64, num_classes)

    def forward(self, x):
        """
        x shape: (batch_size, n_features, time_frames)
        LSTM expects (batch_size, seq_len, input_size)
        """
        # Permute to (batch, time, features)
        x = x.permute(0, 2, 1)

        # LSTM
        out, (h_n, c_n) = self.lstm(x)  # out: (batch, time, hidden*directions)

        # Use last time step
        if self.bidirectional:
            # Concatenate last hidden states from both directions
            last_hidden = torch.cat((h_n[-2], h_n[-1]), dim=1)
        else:
            last_hidden = h_n[-1]

        x = self.fc1(last_hidden)
        x = torch.relu(x)
        x = self.dropout(x)
        x = self.fc2(x)

        return x


# -----------------------------
# TESTING SCRIPT
# -----------------------------
if __name__ == "__main__":
    # Test with dummy data
    batch_size = 4
    n_mels = 64
    time_frames = 130  # example length
    dummy_input = torch.randn(batch_size, n_mels, time_frames)

    model = BaselineLSTM(n_features=n_mels)
    outputs = model(dummy_input)

    print("Output shape:", outputs.shape)
    # Expected: (4, 2)
