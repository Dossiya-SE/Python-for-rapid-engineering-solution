# %%
# ============================================================================================================================
# Name: Dossiya Dakou
# Course: EEE 591: Python for Rapid Engineering Solutions
# Assignment: HW-M12 – Filtering Real Noisy Audio Signals
# Date: July 1, 2026
# AI Citation: I did not use any AI but I used the code of my spring semester 2026.
# Purpose:
# Load a real voice recording, normalize it, add controlled noise, filter the noisy signal in the frequency domain,
# reconstruct the filtered signal, and print only the final mean square error (MSE).
# ============================================================================================================================

import warnings
import numpy as np
from scipy.io import wavfile
from scipy.io.wavfile import WavFileWarning

# Suppress harmless WAV metadata warnings without hiding real runtime errors.
warnings.filterwarnings("ignore", category=WavFileWarning)


# %%
# ============================================================================================================================
# Configuration
# ============================================================================================================================

audio_path = "Audio_Dossiya_Dakou.wav"

# Required final noise amplitude from the assignment.
noise_amp = 0.1

# Cutoff frequency selected to remove high-frequency noise while preserving the main voice content.
F_CO = 2000

# Fixed seed makes the added random noise reproducible across runs.
np.random.seed(0)


# %%
# ============================================================================================================================
# Load the clean audio signal
# ============================================================================================================================

sample_rate, sig_clean = wavfile.read(audio_path)

# The time step is the sampling period used to build the FFT frequency axis.
time_step = 1 / sample_rate


# %%
# ============================================================================================================================
# Prepare and normalize the clean signal
# ============================================================================================================================

# Convert integer audio samples to floating-point values for numerical processing.
sig_clean = sig_clean.astype(np.float64)

# If the recording is stereo, average both channels into one mono signal.
if sig_clean.ndim > 1:
    sig_clean = sig_clean.mean(axis=1)

# Normalize the signal amplitude to the range [-1, 1].
max_amplitude = np.max(np.abs(sig_clean))

if max_amplitude == 0:
    raise ValueError("The audio signal is silent and cannot be normalized.")

sig_clean = sig_clean / max_amplitude

# Keep a clean reference copy for the final MSE calculation.
sig_ref = sig_clean.copy()


# %%
# ============================================================================================================================
# Add controlled Gaussian noise
# ============================================================================================================================

# Generate random noise with the same length as the clean signal.
noise = noise_amp * np.random.randn(len(sig_clean))

# Corrupt the clean signal in the time domain.
sig_noisy = sig_clean + noise


# %%
# ============================================================================================================================
# Transform the noisy signal to the frequency domain
# ============================================================================================================================

# FFT converts the noisy time-domain signal into its frequency-domain representation.
sig_fft = np.fft.fft(sig_noisy)

# Each FFT value is mapped to its corresponding frequency in Hz.
freqs = np.fft.fftfreq(len(sig_noisy), d=time_step)


# %%
# ============================================================================================================================
# Apply the low-pass frequency-domain filter
# ============================================================================================================================

# Copy the noisy spectrum so the original FFT result remains unchanged.
sig_fft_filtered = sig_fft.copy()

# Remove all frequency components above the cutoff on both positive and negative frequency sides.
sig_fft_filtered[np.abs(freqs) > F_CO] = 0


# %%
# ============================================================================================================================
# Reconstruct the filtered signal in the time domain
# ============================================================================================================================

# IFFT converts the filtered frequency-domain signal back to the time domain.
sig_filtered_complex = np.fft.ifft(sig_fft_filtered)

# Retain the real part only; the imaginary part should be numerically close to zero.
sig_filtered = np.real(sig_filtered_complex)


# %%
# ============================================================================================================================
# Calculate and print the final MSE
# ============================================================================================================================

# MSE measures how close the filtered signal is to the original clean signal.
mse = np.mean((sig_ref - sig_filtered) ** 2)

# Assignment requirement: print only the MSE value so I only print the final result without any additional text or formatting.
print(mse)



