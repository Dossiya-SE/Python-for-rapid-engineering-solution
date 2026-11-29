# %%
# ============================================================================================================================
# Name: Dossiya Dakou
# Course: EEE 591
# Assignment: Extra Credit Project - ML-Based Bit Demodulator
# Date: March 9, 2026
#
# Description:
# Compares a classical (least-squares) and an ML (MLPClassifier) bit demodulator over a noisy wireless channel.
# Adapted from m4_signal.py.
#
# AI Usage Statement:
# I used ChatGPT only for conceptual clarification of theoretical signal processing principles (sampling, Fourier/frequency-domain
# concepts, convolution/correlation), estimation theory foundations (least squares and decision rules), modulation/demodulation
# concepts (phase-based bit mapping), and basic Python language structure/syntax. I did not request or receive any code,
# algorithm design, or debugging assistance.
#
# Chat Link: [shared conversation link omitted]
#
# References (documentation used to learn relevant tools/functions):
# - scikit-learn MLPClassifier: https://scikit-learn.org/stable/modules/generated/sklearn.neural_network.MLPClassifier.html
# - scikit-learn train_test_split: https://scikit-learn.org/stable/modules/generated/sklearn.model_selection.train_test_split.html
# - NumPy arctan2: https://numpy.org/doc/stable/reference/generated/numpy.arctan2.html
# - NumPy linalg.inv: https://numpy.org/doc/stable/reference/generated/numpy.linalg.inv.html
# - Matplotlib semilogy: https://matplotlib.org/stable/api/_as_gen/matplotlib.pyplot.semilogy.html
# - NumPy broadcasting: https://numpy.org/doc/stable/user/basics.broadcasting.html
# ============================================================================================================================

from warnings import filterwarnings
filterwarnings('ignore')
import numpy as np
from numpy.linalg import inv
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.neural_network import MLPClassifier

SHOW_PLOTS = False                # set to True to see the plots 
np.random.seed(42)               # reproducibility


# %%
# ============================================================
# Parameters
# ============================================================
N_B = 10**4                # number of bits
N = 3                      # samples per bit
OMEGA = 2 * np.pi / N     # angular frequency (rad/sec)
SNR = 1                   # linear SNR (0 dB)
SIGMA = np.sqrt(0.5 / SNR) # noise std


# %%
# ============================================================
# Generate the Dataset
# ============================================================
# Logic 0 -> cos(OMEGA*t + 0), Logic 1 -> cos(OMEGA*t + pi)
# Received signal: y_i(t) = x_i(t) + n_i(t)
bits = np.random.randint(0, 2, N_B)           # random bits
n = np.arange(0, N, 1)                        # sample points
phases = np.where(bits == 0, 0, np.pi)        # bit-to-phase mapping
x = np.cos(OMEGA * n + phases[:, None])        # clean signals (N_B x N)
wgn = SIGMA * np.random.randn(N_B, N)         # white gaussian noise
y = x + wgn                                   # noisy received signals


# %%
# ============================================================
# I - Classical Demodulator
# ============================================================
# Frequency is known; estimate phase only via least squares:
# c = inv(Ht * H) * Ht * Y
h = np.zeros((N, 2))                          # H matrix
h[:, 0] = np.cos(OMEGA * n)                   # cosine column
h[:, 1] = np.sin(OMEGA * n)                   # sine column

ht = h.T                                      # precompute Ht (reused in Section III)
b = inv(ht @ h)                               # inv(Ht * H)

a = ht @ y.T                                  # Ht * Yt
c = b @ a                                     # coefficients (2 x N_B)

# Quadrant-aware phase estimation (arctan2 avoids division issues)
def fun_phase_est(c):
    phase_1q = np.arctan2(abs(c[1, :]), abs(c[0, :]))
    return np.where(c[0] > 0, phase_1q, np.pi - phase_1q)

phase_est = fun_phase_est(c)                   # estimated phases
bits_est = np.where(phase_est < np.pi / 2, 0, 1) # threshold at pi/2

# BER = # errors / N_B
BER_Classical = [float(np.mean(bits_est != bits))]


# %%
# ============================================================
# II - ML Demodulator
# ============================================================
# Classification: 3 noisy samples -> bit label (0 or 1)
x_train, x_test, y_train, y_test = train_test_split(y, bits, test_size=0.5, random_state=42) # 50/50 split

model = MLPClassifier(hidden_layer_sizes=(10,), max_iter=1000, random_state=42) # Initialize ML model
model.fit(x_train, y_train) # Train ML model on training set
y_pred = model.predict(x_test) # Predict on test set

# BER = 1 - accuracy (test set only)
BER_ML = [float(np.mean(y_pred != y_test))]


# ============================================================
# Print BER values (required format)
# ============================================================
print([round(BER_Classical[0], 4)]) # Print BER for classical demodulator
print([round(BER_ML[0], 4)]) # Print BER for ML demodulator


# %%
# ============================================================
# III - BER vs SNR Curve
# ============================================================
# Sweep SNR from 0 to 10 dB; BER should decrease for both demodulators.
if SHOW_PLOTS:
    snr_dB = np.arange(0, 11, 1)
    snr_linear = 10 ** (snr_dB / 10)           # dB to linear

    ber_classical_curve = [] # stores BER for classical demodulator across SNRs
    ber_ml_curve = [] # stores BER for ML demodulator across SNRs

    for snr_val in snr_linear:
        sigma_i = np.sqrt(0.5 / snr_val) # noise std for this SNR

        # Fresh data at this SNR
        bits_i = np.random.randint(0, 2, N_B)
        phases_i = np.where(bits_i == 0, 0, np.pi)
        x_i = np.cos(OMEGA * n + phases_i[:, None])
        y_i = x_i + sigma_i * np.random.randn(N_B, N)

        # Classical
        a_i = ht @ y_i.T                          # Ht * Yt
        c_i = b @ a_i                             # least squares coefficients
        bits_est_i = np.where(fun_phase_est(c_i) < np.pi / 2, 0, 1) # bit estimates
        ber_classical_curve.append(float(np.mean(bits_est_i != bits_i))) 

        # ML
        x_tr, x_te, y_tr, y_te = train_test_split(y_i, bits_i, test_size=0.5, random_state=42) # 50/50 split
        mdl = MLPClassifier(hidden_layer_sizes=(10,), max_iter=1000, random_state=42) # Initialize ML model
        mdl.fit(x_tr, y_tr) # Train ML model on this SNR's data
        ber_ml_curve.append(float(np.mean(mdl.predict(x_te) != y_te))) # BER for this SNR

    plt.figure()
    plt.semilogy(snr_dB, ber_classical_curve,
                 marker='o', linewidth=1.2,
                 color='blue', label='Classical Demodulator') # color and label for classical curve
    plt.semilogy(snr_dB, ber_ml_curve,
                 marker='s', linewidth=1.2,
                 color='red', label='ML Demodulator') # color and label for ML curve
    plt.xlabel('SNR (dB)')
    plt.ylabel('BER')
    plt.title('BER vs SNR: Classical vs ML Demodulator')
    plt.grid(True, linestyle='--', alpha=0.4)
    plt.legend()
    plt.tight_layout()
    plt.show()


# %%
# ============================================================
# IV - Clean vs Noisy Signal for a Single Bit
# ============================================================
# Show clean x(t) vs noisy y(t) for one bit 0 and one bit 1.
if SHOW_PLOTS:
    idx_0 = np.where(bits == 0)[0][0]
    idx_1 = np.where(bits == 1)[0][0]

    fig, axes = plt.subplots(1, 2, figsize=(10, 4))

    # Bit 0
    axes[0].stem(n, x[idx_0], linefmt='blue', markerfmt='o', basefmt='blue', label='clean x(t)') # plot clean signal for bit 0
    axes[0].stem(n, y[idx_0], linefmt='red', markerfmt='^', basefmt='red', label='noisy y(t)') # plot noisy signal for bit 0
    axes[0].set_title('Bit 0: phase = 0') # set title for bit 0 subplot
    axes[0].set_xlabel('sample') 
    axes[0].set_ylabel('value')
    axes[0].legend()
    axes[0].grid(True, linestyle='--', alpha=0.4)

    # Bit 1
    axes[1].stem(n, x[idx_1], linefmt='blue', markerfmt='o', basefmt='blue', label='clean x(t)')
    axes[1].stem(n, y[idx_1], linefmt='red', markerfmt='^', basefmt='red', label='noisy y(t)')
    axes[1].set_title('Bit 1: phase = pi')
    axes[1].set_xlabel('sample')
    axes[1].set_ylabel('value')
    axes[1].legend()
    axes[1].grid(True, linestyle='--', alpha=0.4)

    plt.suptitle('Clean vs Noisy Signal (SNR = 0 dB)', fontsize=13)
    plt.tight_layout()
    plt.show()


# %%
# ============================================================
# V - Signal Constellation Plot
# ============================================================
# Sample 0 vs sample 1 for all bits, colored by true bit value.
# Cluster overlap = error region.
if SHOW_PLOTS:
    mask_0 = (bits == 0)
    mask_1 = (bits == 1)

    def plot_constellation(ax, y_data, title):
        ax.scatter(y_data[mask_0, 0], y_data[mask_0, 1], s=3, alpha=0.3, color='blue', label='bit 0')
        ax.scatter(y_data[mask_1, 0], y_data[mask_1, 1], s=3, alpha=0.3, color='red', label='bit 1')
        ax.set_title(title)
        ax.set_xlabel('sample 0')
        ax.set_ylabel('sample 1')
        ax.legend(markerscale=5)
        ax.set_aspect('equal')

    fig, axes = plt.subplots(1, 3, figsize=(15, 4))

    plot_constellation(axes[0], y, 'SNR = 0 dB (high noise)')

    sigma_med = np.sqrt(0.5 / 10 ** (5 / 10))
    y_med = x + sigma_med * np.random.randn(N_B, N)
    plot_constellation(axes[1], y_med, 'SNR = 5 dB (medium noise)')

    sigma_high = np.sqrt(0.5 / 10 ** (10 / 10))
    y_high = x + sigma_high * np.random.randn(N_B, N)
    plot_constellation(axes[2], y_high, 'SNR = 10 dB (low noise)')

    plt.suptitle('Signal Constellation: Received Samples Colored by True Bit', fontsize=13)
    plt.tight_layout()
    plt.show()



