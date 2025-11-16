import os
import glob
import torch
from torch.utils.data import Dataset
import random

from preprocessing.audio_preprocess import load_audio, extract_mfcc


class SoundDeepfakeDataset(Dataset):
    """
    Loads audio files from real/ and fake/ directories.
    Applies preprocessing (MFCC extraction).
    Returns tensors for PyTorch models.
    """

    def __init__(self, file_paths, labels, transform=None):
        self.file_paths = file_paths
        self.labels = labels
        self.transform = transform  # optional augmentations

    def __len__(self):
        return len(self.file_paths)

    def __getitem__(self, idx):
        audio_path = self.file_paths[idx]
        label = self.labels[idx]

        # Load audio
        waveform, sr = load_audio(audio_path)

        # Extract MFCC features
        mfcc = extract_mfcc(waveform, sr)

        # Optional augmentations
        if self.transform:
            mfcc = self.transform(mfcc)

        # Convert to torch tensor
        mfcc = torch.tensor(mfcc, dtype=torch.float32)

        return mfcc, torch.tensor(label, dtype=torch.long)


def load_dataset(data_dir="ml/data"):
    """
    Reads the audio dataset from:
    ml/data/real/*.wav
    ml/data/fake/*.wav
    Returns: file_paths (list), labels (list)
    """

    real_files = glob.glob(os.path.join(data_dir, "real", "*.wav"))
    fake_files = glob.glob(os.path.join(data_dir, "fake", "*.wav"))

    file_paths = real_files + fake_files
    labels = [0] * len(real_files) + [1] * len(fake_files)

    return file_paths, labels


def split_dataset(file_paths, labels, train_ratio=0.7, val_ratio=0.15):
    """
    Splits dataset into train/val/test with given ratios.
    """

    combined = list(zip(file_paths, labels))
    random.shuffle(combined)

    file_paths, labels = zip(*combined)

    N = len(file_paths)
    train_end = int(N * train_ratio)
    val_end = train_end + int(N * val_ratio)

    train_files = file_paths[train_end if False else 0:train_end]  # for clarity
    train_labels = labels[0:train_end]

    val_files = file_paths[train_end:val_end]
    val_labels = labels[train_end:val_end]

    test_files = file_paths[val_end:]
    test_labels = labels[val_end:]

    return (train_files, train_labels), (val_files, val_labels), (test_files, test_labels)


def get_dataloaders(batch_size=16, data_dir="ml/data", transform=None):
    """
    Creates PyTorch DataLoaders for training, validation, and testing.
    """

    file_paths, labels = load_dataset(data_dir)
    (train_files, train_labels), (val_files, val_labels), (test_files, test_labels) = split_dataset(file_paths, labels)

    train_dataset = SoundDeepfakeDataset(train_files, train_labels, transform=transform)
    val_dataset = SoundDeepfakeDataset(val_files, val_labels)
    test_dataset = SoundDeepfakeDataset(test_files, test_labels)

    train_loader = torch.utils.data.DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    val_loader = torch.utils.data.DataLoader(val_dataset, batch_size=batch_size, shuffle=False)
    test_loader = torch.utils.data.DataLoader(test_dataset, batch_size=batch_size, shuffle=False)

    return train_loader, val_loader, test_loader
