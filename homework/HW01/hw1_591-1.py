# %% [markdown]
# # hw1_591
# 
# **Name:** Dossiya Dakou  
# **Course:** EEE 591: Python for Rapid Engineering Solutions  
# **Assignment:** hw1_591 — Problem 4  
# **Topic:** Discrete Fourier Transform  
# **Date:** May 20, 2026
# 
# **Academic Integrity Statement:** I used Claude AI to deepen my conceptual understanding of the Discrete Fourier Transform before writing my own code. Specifically, I asked Claude to explain what the DFT is in plain engineering terms, the meaning of the symbols k, n, N, x_time[n], and x_freq[k] in the DFT formula, why the DFT output is complex even when the input is real, and how to translate the summation into a nested-loop algorithm. I also asked for guidance on verification strategy — why np.fft.fft can serve as a reference, why absolute value is the correct way to compare complex numbers, and what max absolute error means in numerical computing. Claude did not write the solution code for me; I wrote, debugged, and reviewed the implementation myself and understand every line of it.
# 
# **Chat link:** : [shared conversation link omitted]
# 
# **NumPy Documentation Consulted:**
# - `numpy.fft.fft` : https://numpy.org/doc/stable/reference/generated/numpy.fft.fft.html
# - `numpy.absolute` (aliased as `np.abs`) : https://numpy.org/doc/stable/reference/generated/numpy.absolute.html
# - `numpy.exp` : https://numpy.org/doc/stable/reference/generated/numpy.exp.html
# 

# %% [markdown]
# ## Problem 4: Discrete Fourier Transform
# 

# %%
# Use NumPy for arrays, complex arithmetic, and FFT validation.
import numpy as np


# %%
# Define the number of samples in the signal.
N = 512

# Use a fixed seed so the same signal is generated every run.
rng = np.random.default_rng(0)

# Generate the discrete time-domain signal.
x_time = rng.random(N)


# %%
# Allocate a complex array for the loop-based DFT result.
x_freq_loop = np.zeros(N, dtype=complex)


# %%
# Compute the DFT directly from the summation formula.
for k in range(N):                                           # Move through each frequency index
    total = 0.0 + 0.0j                                       # Start the complex sum

    for n in range(N):                                       # Move through each time sample
        total += x_time[n] * np.exp(                         # Add one DFT term
            -1j * 2 * np.pi * k * n / N
        )

    x_freq_loop[k] = total                                   # Store one frequency value


# %%
# Keep the loop result under the required variable name.
x_freq = x_freq_loop


# %%
# Arrange frequency indices as a column vector.
k_values = np.arange(N).reshape((N, 1))

# Arrange time indices as a row vector.
n_values = np.arange(N).reshape((1, N))


# %%
# Build the full DFT matrix.
W = np.exp(-1j * 2 * np.pi * k_values * n_values / N)

# Compute the matrix-based DFT.
x_freq_matrix = W @ x_time


# %%
# Compute the FFT reference result.
x_freq_fft = np.fft.fft(x_time)


# %%
# Measure the max complex-magnitude error.
error_loop = np.max(np.abs(x_freq_loop - x_freq_fft))
error_matrix = np.max(np.abs(x_freq_matrix - x_freq_fft))


# %%
# Print the required final errors.
print(f"Max error (loop   vs FFT): {error_loop:.18e}")
print(f"Max error (matrix vs FFT): {error_matrix:.18e}")



