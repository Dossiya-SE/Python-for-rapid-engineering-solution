# %%
################################################################################
# Name: Dossiya Dakou                                                          #
# Course: EEE 591                                                              #
# Assignment: Classical Bit Demodulator                                        #
# Date: May 30, 2026                                                           #
#                                                                              #
# Engineering goal:                                                            #
#   Estimate the bits sent by a BPSK transmitter over a noisy AWGN channel     #
#   and measure performance as bit-error-rate (BER) using a Monte Carlo run.   #
#                                                                              #
# Method:                                                                      #
#   Use the Classical Demodulator of Lecture 4.1 (m4_signal.py), modified to   #
#   estimate the PHASE ONLY, because amplitude and frequency are known here:   #
#     - frequency is known (f0 = 1/N Hz), so 4.1's frequency search is removed #
#     - amplitude is known (A = 1), so 4.1's amplitude estimate is not used    #
#     - the phase uses arctan2 instead of 4.1's arctan (see demodulate cell)   #
#                                                                              #
# Engineering requirements:                                                    #
#   N_B = 100000 transmitted bits                                              #
#   N   = 3 samples per bit                                                    #
#   SNR = 1 (0 dB)                                                             #
#   OMEGA = 2*pi/N rad/sample                                                  #
#   SIGMA = sqrt(0.5 / SNR)                                                    #
#                                                                              #
# Output requirement:                                                          #
#   Print only the BER value.                                                  #
#                                                                              #
# Academic integrity note:                                                     #
#   I use claude AI to understand the concepts and implement the solution.     #
# Link : [shared conversation link omitted]         #
# Links for reference:                                                         #
#      https://numpy.org/doc/stable/user/basics.broadcasting.html              #             
################################################################################

# %%
# Library imports.

import numpy as np

# %%
# Simulation constants (per assignment spec).

N_B = 100_000                          # number of transmitted bits
N = 3                                  # samples per bit
SNR = 1.0                              # per-sample linear SNR (0 dB)
OMEGA = 2.0 * np.pi / N                # angular frequency, f0 = 1/N
SIGMA = np.sqrt(0.5 / SNR)             # per-sample noise std
RANDOM_SEED = 42                       # None for a fresh result each run

# %%
# Reproducible RNG and the per-bit sample times.

rng = np.random.default_rng(RANDOM_SEED)
sample_index = np.arange(N)            # n = 0, 1, ..., N-1

# %%
# Transmitter: map each bit to its BPSK signal.

def modulate(bits):
    """Map bits to clean BPSK signals (0->+cos, 1->-cos), shape (N_B, N)."""
    phases = np.pi * bits                              # 0 -> 0 rad, 1 -> pi rad
    return np.cos(OMEGA * sample_index[None, :] + phases[:, None])

# %%
# Channel: add white Gaussian noise.

def channel(transmitted_signals, sigma, rng):
    """Return received signals y = x + n with zero-mean AWGN of std sigma."""
    noise = sigma * rng.standard_normal(transmitted_signals.shape)
    return transmitted_signals + noise

# %%
# Receiver: classical phase demodulator (Lecture 4.1, phase-only).

def demodulate(received_signals):
    """Estimate bits via least-squares phase of the known-frequency sinusoid."""
    H = np.column_stack((np.cos(OMEGA * sample_index),
                         np.sin(OMEGA * sample_index)))          # 4.1 basis, f0 = 1/N
    coefficients = np.linalg.solve(H.T @ H, H.T @ received_signals.T).T
    alpha_cos = coefficients[:, 0]                               # c0 = cos(phi)
    alpha_sin = coefficients[:, 1]                               # c1 = -sin(phi)

    # arctan2 (not 4.1's arctan): arctan lives in (-pi/2, pi/2) and maps phases
    # 0 and pi to the same value, so it cannot separate the bits; arctan2 can.
    estimated_phases = np.arctan2(-alpha_sin, alpha_cos)
    return (np.abs(estimated_phases) > (np.pi / 2.0)).astype(int)

# %%
# Performance metric: bit-error-rate.

def calculate_ber(bits, estimated_bits):
    """Return the fraction of bits decided incorrectly."""
    return np.mean(bits != estimated_bits)

# %%
# Monte Carlo run.

bits = rng.integers(low=0, high=2, size=N_B)       # equally likely 0/1
transmitted_signals = modulate(bits)
received_signals = channel(transmitted_signals, SIGMA, rng)
estimated_bits = demodulate(received_signals)
ber = calculate_ber(bits, estimated_bits)

# %%
# Output: BER only.

print(ber)

# %%
# Optional visualization (off for submission): BER vs SNR with theory overlay.

SHOW_PLOT = False                          # plotting switch -> off means only BER prints

def plot_ber_vs_snr(snr_db_range=np.arange(0, 11)):
    """Plot simulated BER vs SNR (dB) against the standard BPSK theory curves."""
    from scipy.special import erfc
    import matplotlib.pyplot as plt

    def Q(z):
        return 0.5 * erfc(z / np.sqrt(2.0))

    # Monte Carlo BER at each per-sample SNR point.
    sim_ber = []
    for s_db in snr_db_range:
        s = 10.0 ** (s_db / 10.0)          # per-sample linear SNR
        sigma = np.sqrt(0.5 / s)
        b = rng.integers(0, 2, N_B)
        sim_ber.append(calculate_ber(b, demodulate(channel(modulate(b), sigma, rng))))
    sim_ber = np.array(sim_ber)

    # Theory: per-sample SNR gives Q(sqrt(N*SNR)); for the textbook curve
    # 2*Eb/N0 = N*SNR, so the two coincide after a 10*log10(N/2) dB shift.
    snr_lin = 10.0 ** (snr_db_range / 10.0)
    theory_persample = Q(np.sqrt(N * snr_lin))
    ebn0_db = snr_db_range + 10.0 * np.log10(N / 2.0)
    theory_standard = Q(np.sqrt(2.0 * 10.0 ** (ebn0_db / 10.0)))

    plt.semilogy(snr_db_range, sim_ber, "o", label="simulated")
    plt.semilogy(snr_db_range, theory_persample, "-", label="Q(sqrt(N*SNR))")
    plt.semilogy(ebn0_db, theory_standard, "--", label="standard BPSK vs Eb/N0")
    plt.xlabel("SNR (dB)"); plt.ylabel("BER"); plt.grid(True, which="both")
    plt.legend()
    plt.show()                             # the plotting command (runs only if SHOW_PLOT)

if SHOW_PLOT:                              # off for the deliverable; set True to view
    plot_ber_vs_snr()


