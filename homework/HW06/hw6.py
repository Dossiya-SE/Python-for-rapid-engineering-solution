# %%
####################################################################################################
# HW-M10: Ordinary Differential Equations Using odeint                                             #
#                                                                                                  #
# Name: Dossiya Dakou                                                                              #
# Course: EEE 591: Python for Rapid Engineering Solutions                                          #
# Assignment: HW-M10                                                                               #
# Date: June 2026                                                                                  #
# File for submission: hw6.py                                                                      #
#                                                                                                  #
# Academic Integrity / Learning Support:                                                           #
# I used my own code of spring semester 2026 and made some modifications                           #
#                                                                                                  #
# Assignment requirements applied here:                                                            #
#   - Solve three ordinary differential equations using scipy.integrate.odeint                     #
#   - Use the range 0 <= t <= 7                                                                    #
#   - Use 700 data points                                                                          #
#   - Plot the requested result for each problem                                                   #
#   - Use radians for np.sin() and np.cos()                                                        #
####################################################################################################

# %%
####################################################################################################
# Imports                                                                                          #
####################################################################################################
import numpy as np                                      # numerical operations, arrays, sin/cos/exp
import matplotlib.pyplot as plt                         # plotting
from scipy.integrate import odeint                       # ODE solver required by the assignment

# %%
####################################################################################################
# Plot Configuration                                                                               #
####################################################################################################
# Central plotting settings are placed once here so all figures have a clean and consistent style.

plt.rcParams['figure.figsize'] = (8.5, 4.8)              # figure size in inches
plt.rcParams['figure.dpi'] = 110                         # plot resolution
plt.rcParams['font.size'] = 11                           # default font size
plt.rcParams['lines.linewidth'] = 1.8                    # default line thickness
plt.rcParams['axes.grid'] = True                         # show grid on all plots
plt.rcParams['grid.alpha'] = 0.30                        # grid transparency
plt.rcParams['grid.linestyle'] = '--'                    # dashed grid lines
plt.rcParams['figure.autolayout'] = True                 # prevent label/title overlap

# %%
####################################################################################################
# Global Time Vector                                                                               #
####################################################################################################
# The assignment requires all three problems to use the range 0 to 7 with 700 data points.

TIME_START = 0.0                                         # start time
TIME_END = 7.0                                           # end time
NUM_POINTS = 700                                         # number of data points

time_vec = np.linspace(TIME_START, TIME_END, NUM_POINTS) # time vector used by all problems

print("Time vector created successfully.")
print("Start time:", time_vec[0])
print("End time:", time_vec[-1])
print("Number of data points:", len(time_vec))

# %%
####################################################################################################
# Problem 1: First-Order ODE                                                                       #
####################################################################################################
# Given:
#   y' = cos(t)
#   y(0) = 1
#
# Required:
#   Plot y vs. t.
#
# Course-style interpretation:
#   This is a first-order ODE:
#       dy/dt = f(y, t)
#
#   For this problem:
#       f(y, t) = cos(t)
#
# Engineering/Python note:
#   The derivative depends on time, but it does not depend on the current value y.
####################################################################################################

# %%
####################################################################################################
# Problem 1 Derivative Function                                                                    #
####################################################################################################
def calc_derivative1(ypos, time):
    """Return dy/dt for Problem 1: y' = cos(t)."""
    return np.cos(time)

# %%
####################################################################################################
# Problem 1 Solution                                                                               #
####################################################################################################
# Initial condition:
#   y(0) = 1

y_initial_1 = 1.0

# odeint returns a 2D array. Since this problem has one dependent variable, extract column 0.
yvec1 = odeint(calc_derivative1, y_initial_1, time_vec)[:, 0]

# Exact solution check:
#   y' = cos(t)
#   y = sin(t) + C
#   y(0) = 1 -> C = 1
#   y(t) = sin(t) + 1

y1_exact = np.sin(time_vec) + 1
max_error_problem1 = np.max(np.abs(yvec1 - y1_exact))

print("Problem 1 solved successfully.")
print(f"Maximum absolute error compared with exact solution: {max_error_problem1:.3e}")

# %%
####################################################################################################
# Problem 1 Plot                                                                                   #
####################################################################################################
plt.figure()
plt.plot(time_vec, yvec1, label='odeint solution', color='red')
plt.plot(time_vec, y1_exact, linestyle='--', color='green', label='exact solution')
plt.xlabel('time t')
plt.ylabel('y(t)', rotation=0)
plt.title("Problem 1: y' = cos(t), y(0) = 1")
plt.legend()
plt.show()

# %%
####################################################################################################
# Problem 2: First-Order ODE                                                                       #
####################################################################################################
# Given:
#   y' = -y + t^2*e^(-2t) + 10
#   y(0) = 0
#
# Required:
#   Plot y vs. t.
#   This is a first-order ODE:
#       dy/dt = f(y, t)
#
#   For this problem:
#       f(y, t) = -y + t^2*e^(-2t) + 10
#
# Python translation:
#   t^2       -> time**2
#   e^(-2t)  -> np.exp(-2*time)
####################################################################################################

# %%
####################################################################################################
# Problem 2 Derivative Function                                                                    #
####################################################################################################
def calc_derivative2(ypos, time):
    """Return dy/dt for Problem 2: y' = -y + t^2*e^(-2t) + 10."""
    return -ypos + (time**2) * np.exp(-2*time) + 10

# %%
####################################################################################################
# Problem 2 Solution                                                                               #
####################################################################################################
# Initial condition:
#   y(0) = 0

y_initial_2 = 0.0

# odeint returns a 2D array. Since this problem has one dependent variable, extract column 0.
yvec2 = odeint(calc_derivative2, y_initial_2, time_vec)[:, 0]

print("Problem 2 solved successfully.")
print("Initial value y(0):", yvec2[0])
print("Final computed value y(7):", yvec2[-1])

# %%
####################################################################################################
# Problem 2 Plot                                                                                   #
####################################################################################################
plt.figure()
plt.plot(time_vec, yvec2, color='blue', label='odeint solution')
plt.xlabel('time t')
plt.ylabel('y(t)', rotation=0)
plt.title("Problem 2: y' = -y + t²e⁻²ᵗ + 10, y(0) = 0")
plt.legend()
plt.show()

# %%
####################################################################################################
# Problem 3: Second-Order ODE Converted to a First-Order System                                    #
####################################################################################################
# Given:
#   y'' + 4y' + 4y = 25cos(t) + 25sin(t)
#   y(0)  = 1
#   y'(0) = 1
#
# Required:
#   Plot y vs. t and y' vs. t on the same plot.
#   odeint solves first-order ODEs or first-order systems. Problem 3 contains y'', so we convert it.
#
# Define:
#   z = y'
#
# Then:
#   dy/dt = z
#   dz/dt = y''
#
# Solve the original equation for y'':
#   y'' = 25cos(t) + 25sin(t) - 4y' - 4y
#
# Since z = y':
#   dz/dt = 25cos(t) + 25sin(t) - 4z - 4y
#
# First-order system:
#   dy/dt = z
#   dz/dt = 25cos(t) + 25sin(t) - 4z - 4y
#
# State vector:
#   r = [y, z]
#   r[0] = y
#   r[1] = z = y'
####################################################################################################

# %%
####################################################################################################
# Problem 3 Derivative Function                                                                    #
####################################################################################################
def calc_derivative3(r, time):
    """Return [dy/dt, dz/dt] for Problem 3, where z = y'."""
    y = r[0]                                                # y
    z = r[1]                                                # z = y'

    dydt = z                                                # dy/dt = z
    dzdt = 25*np.cos(time) + 25*np.sin(time) - 4*z - 4*y    # dz/dt = y''

    return np.array([dydt, dzdt], float)

# %%
####################################################################################################
# Problem 3 Solution                                                                               #
####################################################################################################
# Initial conditions:
#   y(0)  = 1
#   y'(0) = 1
#
# Since z = y', the initial state is:
#   [y(0), z(0)] = [1, 1]

init_problem3 = np.array([1.0, 1.0], float)

# odeint returns one column per dependent variable.
ans3 = odeint(calc_derivative3, init_problem3, time_vec)

# Extract solution columns.
ypoints3 = ans3[:, 0]                                      # y(t)
zpoints3 = ans3[:, 1]                                      # z(t) = y'(t)

print("Problem 3 solved successfully.")
print("Initial y(0):", ypoints3[0])
print("Initial y'(0):", zpoints3[0])
print("Final computed y(7):", ypoints3[-1])
print("Final computed y'(7):", zpoints3[-1])

# %%
####################################################################################################
# Problem 3 Plot                                                                                   #
####################################################################################################
plt.figure()
plt.plot(time_vec, ypoints3, label='y', color='green')
plt.plot(time_vec, zpoints3, linestyle='--', label="y'", color='red')
plt.xlabel('time t')
plt.ylabel("y, y'", rotation=0)
plt.title("Problem 3: y and y' vs t")
plt.legend()
plt.show()


