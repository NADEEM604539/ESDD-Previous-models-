import librosa
import numpy as np


# ------------------------------
# BASIC AUDIO LOADING
# ------------------------------
def load_audio(filepath, sr=16000, duration=3.0):
    """
    Loads audio, resamples to 16kHz, trims/pads to fixed duration.
    Returns: waveform, sample_rate
    """

    # Load audio
    waveform, original_sr = librosa.load(filepath, sr=sr)

    # Target length in samples
    target_length = int(sr * duration)

    # Pad or trim to fixed duration (3 seconds default)
    if len(waveform) < target_length:
        # Pad at end with zeros
        pad_width = target_length - len(waveform)
        waveform = np.pad(waveform, (0, pad_width), mode="constant")
    else:
        waveform = waveform[:target_length]

    return waveform, sr


# ------------------------------
# MFCC FEATURE EXTRACTION
# ------------------------------
def extract_mfcc(waveform, sr=16000, n_mfcc=40):
    """
    Extracts MFCC features.
    Returns MFCC with shape: (n_mfcc, time_frames)
    """

    mfcc = librosa.feature.mfcc(
        y=waveform,
        sr=sr,
        n_mfcc=n_mfcc,
        n_fft=1024,
        hop_length=512
    )

    # Normalize (mean-variance)
    mfcc = (mfcc - np.mean(mfcc)) / (np.std(mfcc) + 1e-6)

    return mfcc


# ------------------------------
# MEL SPECTROGRAM (optional, for LSTM model)
# ------------------------------
def extract_melspectrogram(waveform, sr=16000, n_mels=64):
    """
    Computes Mel-Spectrogram.
    Returns shape: (n_mels, time_frames)
    """

    mel_spec = librosa.feature.melspectrogram(
        y=waveform,
        sr=sr,
        n_fft=1024,
        hop_length=512,
        n_mels=n_mels
    )

    mel_spec_db = librosa.power_to_db(mel_spec, ref=np.max)

    # Normalize
    mel_spec_db = (mel_spec_db - np.mean(mel_spec_db)) / (np.std(mel_spec_db) + 1e-6)

    return mel_spec_db


# ------------------------------
# OPTIONAL EXTRA — ZERO MEAN NORMALIZATION
# ------------------------------
def normalize_audio(waveform):
    """
    Normalizes audio waveform to zero mean and unit variance.
    """
    return (waveform - np.mean(waveform)) / (np.std(waveform) + 1e-6)
