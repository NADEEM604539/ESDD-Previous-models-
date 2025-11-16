import numpy as np
import librosa
import random


# -------------------------------------------------
# 1) ADD RANDOM BACKGROUND NOISE
# -------------------------------------------------
def add_noise(mfcc, noise_level=0.005):
    """
    Adds small Gaussian noise to MFCC features.
    """
    noise = np.random.randn(*mfcc.shape) * noise_level
    return mfcc + noise


# -------------------------------------------------
# 2) TIME STRETCH (speed up or slow down)
# -------------------------------------------------
def time_stretch_audio(waveform, rate_range=(0.8, 1.2)):
    """
    Random time stretch between 0.8x and 1.2x speed.
    """
    rate = random.uniform(rate_range[0], rate_range[1])
    stretched = librosa.effects.time_stretch(waveform, rate=rate)
    return stretched


# -------------------------------------------------
# 3) PITCH SHIFT (change pitch slightly)
# -------------------------------------------------
def pitch_shift_audio(waveform, sr=16000, n_steps_range=(-2, 2)):
    """
    Random pitch shift from -2 to +2 semitones.
    """
    n_steps = random.uniform(n_steps_range[0], n_steps_range[1])
    shifted = librosa.effects.pitch_shift(waveform, sr=sr, n_steps=n_steps)
    return shifted


# -------------------------------------------------
# 4) RANDOM LOUDNESS CHANGES
# -------------------------------------------------
def random_gain(waveform, gain_range=(0.8, 1.2)):
    """
    Randomly increase or decrease loudness.
    """
    gain = random.uniform(gain_range[0], gain_range[1])
    return waveform * gain


# -------------------------------------------------
# 5) SPEC-AUGMENT (masking MFCC regions)
# -------------------------------------------------
def spec_augment(mfcc, freq_mask=8, time_mask=10):
    """
    Applies frequency and time masking on MFCC features.
    This helps prevent overfitting.
    """

    augmented = mfcc.copy()
    num_mels, num_frames = augmented.shape

    # Frequency mask
    f = random.randint(0, freq_mask)
    f_start = random.randint(0, num_mels - f)
    augmented[f_start:f_start + f, :] = 0

    # Time mask
    t = random.randint(0, time_mask)
    t_start = random.randint(0, num_frames - t)
    augmented[:, t_start:t_start + t] = 0

    return augmented


# -------------------------------------------------
# MASTER AUGMENTATION PIPELINE
# -------------------------------------------------
def apply_augmentations(mfcc, enable_specaugment=True):
    """
    Combines multiple augmentations together.
    Called in Dataset class (optional).
    """

    # Step 1: Add random noise
    mfcc = add_noise(mfcc)

    # Step 2: SpecAugment
    if enable_specaugment:
        mfcc = spec_augment(mfcc)

    return mfcc
