# %%
###############################################################################
# hw2                                                                         #
#                                                                             #
# Name: Dossiya Dakou                                                         #
# Course: EEE 419/591: Python for Rapid Engineering Solutions                 #
# Assignment: Homework 2                                                      #
# Date: May 20, 2026                                                          #
#                                                                             #
# Academic Integrity Statement:                                               #
# I used Claude AI only for conceptual mentorship, including help             #
# understanding the mathematics of definite and improper integrals,           #
# numerical-error sources, method-choice reasoning for manual                 #
# integration versus scipy.integrate.quad, handling of infinite               #
# integration limits, and general Python concepts such as np.linspace,        #
# f-string formatting, and function-as-argument design.                       #
#                                                                             #
# I reviewed, tested, edited, and take full responsibility for the            #
# final implementation submitted in this file.                                #
#                                                                             #
# Chat link:                                                                  #
# [shared conversation link omitted]                #
#                                                                             #
# Documentation Consulted:                                                    #
# - Ayars, E. (2013). Computational Physics with Python, Version 0.9.         #
#   Section 2.1: Numeric Integration, pp. 56-65.                              #
#   Used for manual numerical integration, step-size reasoning,               #
#   trapezoidal/simple integration ideas, and numerical-error behavior.       #
#                                                                             #
# - Ayars, E. (2013). Computational Physics with Python, Version 0.9.         #
#   Section 3.1: Scipy, p. 77.                                                #
#   Used for scipy.integrate.quad and direct infinite integration.            #
#                                                                             #
# - SciPy Documentation: scipy.integrate.quad.                                #
#   Used to understand the quad function, returned integral value,            #
#   estimated error, and integration over finite and infinite intervals.      #
###############################################################################




# %%
###############################################################################
# Imports                                                                     #
###############################################################################

# NumPy is used because this homework needs reliable numerical constants
# and numerical arrays. In particular, np.pi gives the expected pi value,
# np.inf represents infinity for the improper integral, and np.linspace
# creates evenly spaced points for the manual integration grid.
#
# quad is imported from scipy.integrate because the assignment explicitly
# asks for the scipy.integrate.quad package in Problem 1, and also allows
# a package method for the infinite integral in Problem 2.

import numpy as np
from scipy.integrate import quad




# %% [markdown]
# # Problem 1
# Finite integral accuracy comparison.
# 
# 
# 

# %%
###############################################################################
# Problem 1: Finite Integral                                                  #
#                                                                             #
# Goal: Compute the integral of a*x^5 + b*x^2 - c from -4 to 5.               #
#                                                                             #
# Method 1: Use scipy.integrate.quad as the accurate reference method.        #
# Method 2: Use manual trapezoidal integration with a suitable step size.     #
#                                                                             #
# Output: Print Method 1, Method 2, and the percentage error.                 #
###############################################################################

# This problem is a finite integral because both limits are real numbers:
# lower limit = -4 and upper limit = 5.
#
# The engineering idea is to compare a reliable built-in integration method
# against a manual area-approximation method. The comparison is meaningful
# because both methods evaluate the same mathematical function on the same
# interval, then the manual method error is measured relative to quad.




# %%
###############################################################################
# Problem 1 Helper Function: Integrand                                        #
###############################################################################

def integrand_problem1(x, a, b, c):
    """
    Evaluate the function inside the Problem 1 integral.

    The assignment gives:
        f(x) = a*x^5 + b*x^2 - c

    This function is intentionally simple: it only evaluates the mathematical
    expression. It does not print, integrate, or compute error. Keeping it pure
    makes it safe to reuse in both integration methods.
    """

    # This is the most important formula line for Problem 1.
    # The assignment shows x raised to the fifth power, so the Python code
    # must use x**5. Using x^5 would be incorrect because ^ is not exponentiation
    # in Python. Using x**3 would also be incorrect because it would change the
    # mathematical problem.
    return a * x**5 + b * x**2 - c




# %%
###############################################################################
# Problem 1 Helper Function: Manual Trapezoidal Integration                   #
###############################################################################

def manual_trapezoidal_integration(a, b, c, x_start, x_end, dx):
    """
    Approximate the integral using the trapezoidal rule.

    The interval is split into small pieces.
    Each piece is treated like a trapezoid.
    The total area is the sum of all trapezoid areas.

    In engineering terms, dx controls the resolution of the approximation.
    A smaller dx usually improves accuracy, but it also increases runtime.
    """

    # The total interval length is x_end - x_start.
    # Dividing by dx tells us approximately how many small slices are needed.
    # round() is used so that small floating-point representation errors do not
    # accidentally create one extra or one missing interval.
    num_intervals = int(round((x_end - x_start) / dx))

    # The manual method needs grid points from x_start to x_end.
    # There are num_intervals slices, so there must be num_intervals + 1 points.
    # np.linspace is used instead of np.arange because linspace guarantees the
    # first and last grid points match the integration limits exactly.
    x_values = np.linspace(x_start, x_end, num_intervals + 1)

    # The variable area is the accumulator.
    # It starts at zero and grows as each trapezoid area is added.
    area = 0.0

    # This loop is the manual numerical integration step.
    # Each pass through the loop calculates the area of one thin trapezoid
    # between two neighboring x-values.
    for i in range(num_intervals):
        # Left and right endpoints of the current small interval.
        x_left = x_values[i]
        x_right = x_values[i + 1]

        # Function heights at the left and right endpoints.
        # These are the two vertical sides of the trapezoid.
        y_left = integrand_problem1(x_left, a, b, c)
        y_right = integrand_problem1(x_right, a, b, c)

        # Trapezoid area = average of the two heights times the width.
        # The width is x_right - x_left, which is approximately dx.
        area += 0.5 * (y_left + y_right) * (x_right - x_left)

    # After all small trapezoids have been added, area is the Method 2 estimate.
    return area




# %%
###############################################################################
# Problem 1 Input                                                             #
###############################################################################

# The assignment says the code should expect three numbers separated by spaces.
# Therefore, this line reads one input string, splits it into three pieces,
# and converts those pieces into numbers.
#
# I do not add range-checking here because the prompt says the inputs are
# expected to be between -10 and 10. The assignment is testing integration,
# not input validation.
#
# Example input:
# -2 6 0

a, b, c = map(float, input("Input a set of 3 numbers between -10 and 10: ").split())




# %%
###############################################################################
# Problem 1 Settings                                                          #
###############################################################################

# These are the fixed integration limits from the assignment.
# They should not be changed because the required integral is from -4 to 5.
x_start = -4
x_end = 5

# dx is the manual-integration step size.
# dx = 0.001 gives 9000 slices over an interval of length 9.
# This is small enough to make the trapezoidal estimate close to quad,
# but not so small that it ignores the assignment warning about runtime.
dx = 0.001




# %%
###############################################################################
# Problem 1 Method 1: scipy.integrate.quad                                    #
###############################################################################

# Method 1 is the scipy.integrate.quad calculation required by the assignment.
# quad returns two values:
#   1. the estimated integral value
#   2. an internal error estimate from the integration routine
#
# args=(a, b, c) passes the user coefficients into integrand_problem1.
method1_value, method1_error = quad(
    integrand_problem1,
    x_start,
    x_end,
    args=(a, b, c)
)




# %%
###############################################################################
# Problem 1 Method 2: Manual Trapezoidal Integration                          #
###############################################################################

# Method 2 is the manual numerical integration method.
# It uses the same function and same limits as Method 1, so the comparison is fair.
# The only difference is the numerical method used to estimate the area.
method2_value = manual_trapezoidal_integration(a, b, c, x_start, x_end, dx)




# %%
###############################################################################
# Problem 1 Percentage Error and Output                                       #
###############################################################################

# The assignment defines percentage error as:
# |Accurate Method - Inaccurate Method| / |Accurate Method| * 100%.
#
# Here, Method 1 is treated as the accurate reference method because it uses quad.
# Method 2 is the approximate manual method.
#
# abs() is used because error is a magnitude. If Method 2 is slightly above or
# slightly below Method 1, the size of the error should still be positive.
if method1_value != 0:
    percentage_error = abs((method1_value - method2_value) / method1_value) * 100
    percentage_error_text = f"{percentage_error:.4f}%"
else:
    # If the accurate reference value is zero, the percentage-error denominator
    # would be zero. In that rare case, percentage error is not mathematically
    # defined, so the code reports that clearly instead of dividing by zero.
    percentage_error_text = "undefined because Method 1 is zero"

# The instruction asks to print the value from each method and the percentage error.
# The .4f format matches the style of the example output.
print(f"Method 1: I1 = {method1_value:.4f}")
print(f"Method 2: I1 = {method2_value:.4f}")
print(f"Percentage error: {percentage_error_text}")




# %% [markdown]
# # Problem 2
# Infinite integral accuracy comparison.
# 
# 
# 

# %%
###############################################################################
# Problem 2: Infinite Integral                                                #
#                                                                             #
# Goal: Compute the integral of 1/(1+x^2) from 0 to infinity.                 #
# The known expected value is pi/2.                                           #
#                                                                             #
# Method 1: Use substitution x = tan(u), changing limits to 0 and pi/2.       #
# Method 2: Use scipy.integrate.quad directly from 0 to infinity.             #
#                                                                             #
# Output: Print both method values and absolute differences from pi/2.        #
###############################################################################

# This problem is an improper integral because the upper limit is infinity.
# The assignment asks for two approaches:
#   Method 1: use substitution first, then integrate over finite limits.
#   Method 2: use a package method that can integrate directly to infinity.
#
# The known answer pi/2 gives a clean benchmark for checking both methods.




# %%
###############################################################################
# Problem 2 Reference Value                                                   #
###############################################################################

# The exact value of the integral from 0 to infinity of 1/(1+x^2) is pi/2.
# This comes from the antiderivative arctan(x), or equivalently from the
# substitution x = tan(u).
expected_value = np.pi / 2




# %%
###############################################################################
# Problem 2 Method 1 Helper Function: Substitution Integrand                  #
###############################################################################

def substitution_integrand(u):
    """
    Evaluate the transformed integrand using x = tan(u).

    Original integrand after substitution:
        1 / (1 + tan(u)^2)

    Derivative from the substitution:
        dx/du = sec^2(u) = 1/cos(u)^2

    The transformed integrand is:
        [1 / (1 + tan(u)^2)] * [1 / cos(u)^2]

    This expression simplifies to 1, but writing the full transformed expression
    shows the substitution and Jacobian clearly in the code.
    """

    # First factor: original function 1/(1+x^2) after replacing x by tan(u).
    # Second factor: dx/du from the substitution x = tan(u).
    # Multiplying both factors gives the transformed integrand.
    return (1.0 / (1.0 + np.tan(u)**2)) * (1.0 / np.cos(u))**2




# %%
###############################################################################
# Problem 2 Method 1: Substitution Method                                     #
###############################################################################

# With x = tan(u), the new limits are:
#   x = 0         gives u = 0
#   x -> infinity gives u -> pi/2
#
# The assignment says the substitution can be done on paper or in code,
# but the integration itself must still be computed using a Python integration
# command. Therefore, quad is used here on the transformed finite interval.
method1_I2, method1_I2_error = quad(
    substitution_integrand,
    0,
    np.pi / 2
)




# %%
###############################################################################
# Problem 2 Method 2 Helper Function: Original Integrand                      #
###############################################################################

def original_integrand(x):
    """
    Evaluate the original function for the improper integral.

    Mathematical expression:
        f(x) = 1 / (1 + x^2)

    This function is used only for Method 2, where quad is allowed to handle
    the infinite upper limit directly.
    """

    # Python uses ** for powers, so x^2 is written as x**2.
    return 1 / (1 + x**2)




# %%
###############################################################################
# Problem 2 Method 2: Direct Infinite Integration                             #
###############################################################################

# The problem statement allows a package that calculates infinite integrals
# without substitution for Method 2.
#
# np.inf tells quad that the upper integration limit is infinity.
method2_I2, method2_I2_error = quad(
    original_integrand,
    0,
    np.inf
)




# %%
###############################################################################
# Problem 2 Differences and Output                                            #
###############################################################################

# Problem 2 asks for absolute difference from the expected answer.
# This is different from Problem 1, where the requested error was percentage error.
#
# abs() makes the difference positive whether the numerical result is slightly
# above or slightly below pi/2.
difference_method1 = abs(method1_I2 - expected_value)
difference_method2 = abs(method2_I2 - expected_value)

# The assignment asks for the number first and the method label afterward.
# The integral values are printed with 8 digits after the decimal point.
print(f"{method1_I2:.8f}  # I2 Method 1")
print(f"{method2_I2:.8f}  # I2 Method 2")

# The differences are printed with up to 16 digits after the decimal point,
# which follows the instruction to show enough digits but not more than 16.
print(f"{difference_method1:.16f}  # Difference Method 1")
print(f"{difference_method2:.16f}  # Difference Method 2")



