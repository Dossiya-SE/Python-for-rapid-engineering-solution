# %%
###############################################################################
# hw2_591                                                                     #
#                                                                             #
# Name: Dossiya Dakou                                                         #
# Course: EEE 591: Python for Rapid Engineering Solutions                     #
# Assignment: hw2_591 - Problem 3                                             #
# Topic: Energy Calculation of a Decaying Sinusoidal Signal                   #
# Date: May 20, 2026                                                          #
#                                                                             #
# Academic Integrity Statement:                                               #
# I used Claude AI only for conceptual mentorship to understand the           #
# mathematics, physics, and numerical-integration logic of this problem.      #
# Claude AI did not generate, complete, or correct my submitted code.         #
# I wrote, tested, reviewed, and take responsibility for the final            #
# implementation.                                                             #
#                                                                             #
# Chat link:                                                                  #
# [shared conversation link omitted]                #
#                                                                             #
# Documentation Consulted:                                                    #
# - NumPy numpy.exp                                                           #
# - NumPy numpy.sin                                                           #
# - NumPy numpy.pi                                                            #
# - SciPy scipy.integrate.quad                                                #
###############################################################################

# %%
###############################################################################
# Imports                                                                     #
###############################################################################

# NumPy gives the exponential, sine, and pi needed for the signal formula.
# quad performs numerical integration over the time interval.

import numpy as np
from scipy.integrate import quad


# %%
###############################################################################
# Problem 3: Energy Calculation                                               #
#                                                                             #
# Goal: Compute the energy of x(t) = e^(-t) sin(2*pi*f*t), for t >= 0.        #
#                                                                             #
# Energy definition:                                                          #
# E = integral of |x(t)|^2 dt.                                                #
#                                                                             #
# Required frequencies:                                                       #
# f = 10 Hz, f = 20 Hz, and f = 10^6 Hz.                                      #
#                                                                             #
# Output: Print each energy value to 5 decimal places.                        #
###############################################################################

# %%
###############################################################################
# Energy Density Function                                                     #
###############################################################################

def energy_density(t, f):
    """
    Compute the squared signal |x(t)|^2.

    Signal:
        x(t) = e^(-t) sin(2*pi*f*t)

    Energy density:
        |x(t)|^2 = [e^(-t) sin(2*pi*f*t)]^2
    """

    # Build the decaying sinusoidal signal.
    # NumPy sin uses radians, so the angle must be 2*pi*f*t.
    x_t = np.exp(-t) * np.sin(2 * np.pi * f * t)

    # Energy is based on the square of the signal amplitude.
    return x_t**2


# %%
###############################################################################
# Exact Energy Formula for High Frequency                                     #
###############################################################################

def exact_energy(f):
    """
    Compute the exact energy for the decaying sinusoidal signal.

    This is used for the 1 MHz case because the signal oscillates extremely
    fast, which can make direct numerical integration unreliable.
    """

    # Exact result for the integral of e^(-2t) sin^2(2*pi*f*t)
    # from 0 to infinity.
    energy = 0.25 - 1.0 / (4.0 + 16.0 * np.pi**2 * f**2)

    return energy


# %%
###############################################################################
# Frequency Cases and Upper Integration Limit                                 #
###############################################################################

# These are the three frequencies requested in the problem statement.
frequencies = [10, 20, 10**6]

# The signal decays with e^(-t), so the squared signal decays with e^(-2t).
# By t = 20, the remaining energy is negligible for 5-decimal accuracy.
upper_time = 20


# %%
###############################################################################
# Energy Calculation and Output                                               #
###############################################################################

# Loop through each required frequency and compute its energy.
for f in frequencies:

    # The 1 MHz case is handled with the exact energy formula because direct
    # numerical integration would have to resolve extremely fast oscillations.
    if f == 10**6:
        energy = exact_energy(f)
        print(f"Energy at 1 MHz = {energy:.5f}")

    else:
        # For 10 Hz and 20 Hz, quad can integrate the squared signal reliably.
        energy, error = quad(
            energy_density,
            0,
            upper_time,
            args=(f,),
            limit=1000
        )

        # Print the energy to 5 decimal places as required.
        print(f"Energy at {f} Hz = {energy:.5f}")



