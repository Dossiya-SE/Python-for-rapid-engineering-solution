# %%
####################################################################################################
# HW-M11: Monte Carlo Estimation of Pi                                                             #
#                                                                                                  #
# Name: Dossiya Dakou                                                                              #
# Course: EEE 591: Python for Rapid Engineering Solutions                                          #
# Assignment: HW-M11                                                                               #
# Date: June 2026                                                                                  #
#                                                                                                  #
# Academic Integrity / Learning Support:                                                           #
# I used my own code of spring semester 2026 and made some modifications                           #
#                                                                                                  #
# Assignment requirements applied here:                                                            #
#   - Use random numbers to estimate the value of pi                                               #
#   - Generate x and y values uniformly in the interval [0, 1)                                     #
#   - Test whether each point is inside the quarter circle                                         #
#   - Use precision levels from 10^-1 through 10^-7                                                #
#   - Run 100 attempts for each precision level                                                    #
#   - Give up after 10,000 generated points if precision is not reached                            #
#   - Average only the successful attempts at each precision level                                 #
#   - Print the precision, number of successes, and average pi value                               #
####################################################################################################

# %%
####################################################################################################
# Imports                                                                                          #
####################################################################################################
import numpy as np                                      # numerical operations and value of pi
from random import random                               # random numbers uniformly distributed in [0, 1)

# %%
####################################################################################################
# Global Parameters                                                                                #
####################################################################################################
# The assignment requires 100 attempts at each precision level.
# Each attempt stops after 10,000 generated points if the target precision is not reached.

MAX_POINTS = 10000                                      # maximum random points per attempt
NUM_ATTEMPTS = 100                                      # number of attempts per precision level

precisions = [10**(-i) for i in range(1, 8)]             # 10^-1 through 10^-7

print("Precision levels:", precisions)
print("Maximum points per attempt:", MAX_POINTS)
print("Number of attempts per precision:", NUM_ATTEMPTS)

# %%
####################################################################################################
# Monte Carlo Idea                                                                                 #
####################################################################################################
# A random point (x, y) is generated in the unit square:
#   0 <= x < 1
#   0 <= y < 1
#
# The point is inside the quarter circle if:
#   x^2 + y^2 <= 1
#
# The ratio of points inside the quarter circle to the total number of points approximates pi/4.
# Therefore:
#   pi_estimate = 4 * inside / total
####################################################################################################

# %%
####################################################################################################
# Function: One Monte Carlo Attempt                                                                #
####################################################################################################
def one_attempt(precision, max_points):
    """Run one Monte Carlo attempt to estimate pi at a given precision."""

    inside = 0                                           # number of points inside the quarter circle
    total = 0                                            # total number of generated points
    pi_est = 0.0                                         # current estimate of pi

    while total < max_points:
        x = random()                                     # random x value in [0, 1)
        y = random()                                     # random y value in [0, 1)

        if x*x + y*y <= 1.0:                             # point is inside the quarter circle
            inside += 1

        total += 1
        pi_est = 4.0 * inside / total                    # current Monte Carlo estimate of pi

        if abs(pi_est - np.pi) <= precision:             # successful attempt
            return True, pi_est

    return False, pi_est                                 # attempt failed after max_points

# %%
####################################################################################################
# Function: Run One Precision Level                                                                #
####################################################################################################
def run_precision(precision, num_attempts, max_points):
    """Run 100 attempts for one precision level and average the successful attempts only."""

    success_count = 0                                    # number of successful attempts
    pi_sum = 0.0                                         # sum of pi estimates from successful attempts

    for attempt in range(num_attempts):
        success, pi_est = one_attempt(precision, max_points)

        if success:
            success_count += 1
            pi_sum += pi_est

    if success_count > 0:
        avg_pi = pi_sum / success_count
        return success_count, avg_pi

    return 0, None

# %%
####################################################################################################
# Main Program                                                                                     #
####################################################################################################
# Run the Monte Carlo simulation for each precision level.
# Store the precision, number of successful attempts, and average pi value.

results = []

for precision in precisions:
    success_count, avg_pi = run_precision(precision, NUM_ATTEMPTS, MAX_POINTS)
    results.append((precision, success_count, avg_pi))

print("Simulation completed successfully.")

# %%
####################################################################################################
# Print Results                                                                                    #
####################################################################################################
# Required output style:
#   precision success number_of_successes times average_pi
# or:
#   precision no success

for precision, success_count, avg_pi in results:
    if success_count > 0:
        print(precision, "success", success_count, "times", avg_pi)
    else:
        print(precision, "no success")


