# %%
################################################################################################################
# Project 3 – Nonlinear Diode Circuit and Ideality Factor Estimation                                           #
#                                                                                                              #
# Name: Dossiya Dakou                                                                                          #
# Course: EEE 591: Python for Rapid Engineering Solutions                                                      #
# Assignment: Project 3 (fsolve + leastsq for Diode I-V Analysis)                                              #
# Topic: Shockley Diode Equation, Nonlinear Circuit Solving, and Parameter Extraction                          #
# Date: March 25, 2026                                                                                         #
# I did not used any AI tools for this assignment.                                                             #
# I consulted my spring semester 2026 and made some modifications                                              #                 
#                                                                                                              #
# Documentation Consulted:                                                                                     #
#     - scipy.optimize.fsolve                                                                                  #
#     - scipy.optimize.least_squares                                                                           #
#     - numpy.linspace                                                                                         #
#     - matplotlib.pyplot.plot                                                                                 #
#     - matplotlib.pyplot.xlabel                                                                               #
#     - matplotlib.pyplot.ylabel                                                                               #
#     - matplotlib.pyplot.title                                                                                #
################################################################################################################

# %%
################################################################################################################
# Imports                                                                                                      #
################################################################################################################
from pathlib import Path
import warnings

import numpy as np
import matplotlib.pyplot as plt
from scipy import optimize




# %%
################################################################################################################
# Physical Constants                                                                                           #
################################################################################################################
Q  = 1.6021766208e-19      # elementary charge (C)
KB = 1.380648e-23          # Boltzmann constant (J/K)

print('Physical constants defined:')
print(f'  Q  = {Q:.6e} C')
print(f'  KB = {KB:.6e} J/K')




# %%
################################################################################################################
# Problem 1 Constants                                                                                          #
################################################################################################################
P1_IS       = 1.0e-9       # reverse saturation current (A)
P1_N        = 1.7          # ideality factor
P1_R        = 11.0e3       # series resistance (Ohm)
P1_T        = 350.0        # temperature (K)
P1_VDD_MIN  = 0.1          # minimum source voltage (V)
P1_VDD_MAX  = 2.5          # maximum source voltage (V)
P1_VDD_NPTS = 25           # 0.1 V to 2.5 V in 0.1 V steps -> 25 points
P1_VD_GUESS = 0.1          # warm-start initial guess for fsolve (V)

print('Problem 1 constants:')
print(f'  Is  = {P1_IS:.3e} A')
print(f'  n   = {P1_N}')
print(f'  R   = {P1_R/1e3:.1f} kOhm')
print(f'  T   = {P1_T} K')
print(f'  Vt  = {KB*P1_T/Q*1e3:.4f} mV  (thermal voltage kT/q)')
print(f'  nVt = {P1_N*KB*P1_T/Q*1e3:.4f} mV  (ideality-scaled thermal voltage)')




# %%
################################################################################################################
# Problem 2 Known Parameters                                                                                   #
################################################################################################################
# known parameters
P2_AREA     = 1.0e-8       # diode area (m^2)
P2_T        = 375.0        # temperature (K)
P2_PHI      = 0.89         # known barrier height (eV)
P2_R        = 1150.0       # known series resistance (Ohm)

# initial guess for the unknown parameter to be optimized by least squares method
P2_N_INIT   = 1.5          # first guess for ideality
# Note: The initial guess for n is crucial for the convergence of the numerical method.
print('Problem 2 known parameters:')
print(f'  Area = {P2_AREA:.2e} m^2')
print(f'  T    = {P2_T} K')
print(f'  phi  = {P2_PHI} eV')
print(f'  R    = {P2_R:.1f} Ohm')
print(f'  Vt   = {KB*P2_T/Q*1e3:.4f} mV')


# %%
################################################################################################################
# Optimization Settings                                                                                        #
################################################################################################################
# optimization settings for fsolve and least squares methods 
# These settings control the convergence criteria and maximum iterations for the numerical solvers.
FIT_TOL_AVG_ERR   = 1.0e-6    # stop when avg normalized residual < this
FIT_TOL_PARAM     = 1.0e-10   # stop when parameters stop changing
FIT_MAX_ITER      = 300       # safety cap to prevent infinite loop
DEBUG_LEASTSQ     = False     # set True to print leastsq convergence messages
# Note: Tuning these parameters may be necessary to achieve convergence, 
# especially for the least squares method which can be sensitive to 
# the initial guess and the nature of the residuals.
print('Optimization settings:')
print(f'  FIT_TOL_AVG_ERR = {FIT_TOL_AVG_ERR:.1e}')
print(f'  FIT_TOL_PARAM   = {FIT_TOL_PARAM:.1e}')
print(f'  FIT_MAX_ITER    = {FIT_MAX_ITER}')
print(f'  DEBUG_LEASTSQ   = {DEBUG_LEASTSQ}')




# %%
################################################################################################################
# Helper Function: Compute Saturation Current                                                                  #
################################################################################################################
###############################################################################
# Helper function: compute Is from phi
# Inputs:
#   area      - diode area (m^2)
#   temp      - temperature in Kelvin
#   phi_value - barrier height (eV)
# Output:
#   is_value  - reverse bias saturation current (A)
###############################################################################
# This function computes the reverse saturation current (Is) based on the diode area, temperature, and barrier height (phi).
def compute_is(area, temp, phi_value):
    phi_scalar = np.atleast_1d(phi_value)[0]
    return area * temp * temp * np.exp(-phi_scalar * Q / (KB * temp))




# %%
################################################################################################################
# Shared Physics Function: Shockley Diode Equation                                                             #
################################################################################################################
###############################################################################
# Shared physics function: Shockley diode equation
# Inputs:
#   vd        - diode voltage (V)
#   ide_value - ideality factor n
#   temp      - temperature (K)
#   is_value  - reverse saturation current (A)
# Output:
#   diode_i   - diode current (A)
###############################################################################

def compute_diode_current(vd, ide_value, temp, is_value): # compute the diode current using the Shockley equation
    n_scalar = float(np.atleast_1d(ide_value)[0])         # ensure ide_value is a scalar and convert to float
    n_vt = n_scalar * KB * temp / Q                       # compute the ideality-scaled thermal voltage n*Vt
    arg = np.asarray(vd, dtype=np.float64) / n_vt         # compute the argument vd/(n*Vt) for the exponential

   # Use expm1(x) instead of exp(x)-1 for better accuracy at small x.
    # Suppress expected over/underflow during bad trial guesses.
    # If the result becomes non-finite, the caller will penalize that set.
    with np.errstate(over='ignore', under='ignore', invalid='ignore'):
        diode_i = is_value * np.expm1(arg)
    return diode_i




# %%
################################################################################################################
# Shared Residual Function for fsolve                                                                          #
################################################################################################################
###############################################################################
# Shared residual function for fsolve
# KCL at the node between the resistor and the diode:
#   (Vs - Vd)/R - Id(Vd) = 0
# Inputs:
#   vd        - guessed diode voltage (the variable fsolve changes)
#   vs        - source voltage (fixed)
#   r_value   - series resistance (fixed)
#   ide_value - ideality factor (fixed)
#   temp      - temperature (fixed)
#   is_value  - reverse saturation current (fixed)
# Output:
#   residual  - should be driven to 0 by fsolve
###############################################################################
# This function computes the residual of the KCL equation at the node between the resistor and the diode. 
# The residual is the difference between the current through the resistor and the current through the diode. 
# fsolve will adjust vd to try to make this residual zero, which corresponds to satisfying KCL at that node. 
def solve_diode_v(vd, vs, r_value, ide_value, temp, is_value):
    i_resistor = (vs - vd) / r_value
    i_diode    = compute_diode_current(vd, ide_value, temp, is_value)
    return i_resistor - i_diode




# %%
################################################################################################################
# Shared Forward Solver                                                                                        #
################################################################################################################
###############################################################################
# Shared forward solver: solve the diode voltage/current at each source voltage
# Inputs:
#   src_v     - array of source voltages (V)
#   r_value   - series resistance (Ohm)
#   ide_value - ideality factor
#   temp      - temperature (K)
#   is_value  - reverse saturation current (A)
# Outputs:
#   est_v     - solved diode voltage array (V)
#   diode_i   - solved diode current array (A)
###############################################################################

def solve_current_array(src_v, r_value, ide_value, temp, is_value):
    src_v = np.asarray(src_v, dtype=np.float64)
    est_v = np.zeros_like(src_v, dtype=np.float64)

    # Use a warm-start approach: start with an initial guess for the first point, then use each solution as the next guess.
    prev_v = P1_VD_GUESS

    for index in range(len(src_v)):
        root, info, ier, mesg = optimize.fsolve(
            solve_diode_v,
            prev_v,
            args=(src_v[index], r_value, ide_value, temp, is_value),
            xtol=1.0e-12,
            maxfev=400,
            full_output=True,
        )
        prev_v = float(root[0])
        est_v[index] = prev_v

        # Check for convergence and penalize non-convergence or large residuals by setting future estimates to NaN.
        resid_mag = float(np.max(np.abs(np.atleast_1d(info.get('fvec', np.nan)))))
        if (not np.isfinite(prev_v)) or (not np.isfinite(resid_mag)):
            est_v[index:] = np.nan
            break
        if (ier != 1) and (resid_mag > 1.0e-8):
            est_v[index:] = np.nan
            break

    diode_i = compute_diode_current(est_v, ide_value, temp, is_value)
    return est_v, diode_i




# %%
################################################################################################################
# Problem 2 Helper: Bad Guess Penalty                                                                          #
################################################################################################################
# Helper for Problem 2: penalty residual for non-physical parameter guesses
def bad_guess_penalty(meas_i, scale=1.0e6):
    return np.full_like(meas_i, scale, dtype=np.float64)




# %%
################################################################################################################
# Problem 2 Note: Fixed Phi                                                                                    #
################################################################################################################
###############################################################################
# Problem 2 note: phi is fixed by the project handout.
# The only optimized parameter in Problem 2 is the ideality factor n.
###############################################################################


# %%
################################################################################################################
# Problem 2 Residual Function: Optimize n                                                                      #
################################################################################################################
###############################################################################
# Problem 2 residual: optimize ideality factor n
###############################################################################
# This function computes the residual for optimizing the ideality factor (n) in Problem 2.
def opt_n(ide_value, r_value, phi_value, area, temp, src_v, meas_i):
    ide_scalar = float(np.atleast_1d(ide_value)[0])
    r_scalar   = float(np.atleast_1d(r_value)[0])
    phi_scalar = float(np.atleast_1d(phi_value)[0])
# Check for non-physical parameter guesses and return a large penalty if any are found.
    if (phi_scalar <= 0.0) or (ide_scalar <= 0.0) or (r_scalar <= 0.0):
        return bad_guess_penalty(meas_i)
# Compute Is from the fixed phi value, then solve for the predicted current at each source voltage.
    is_value = compute_is(area, temp, phi_scalar)
    _, pred_i = solve_current_array(src_v, r_scalar, ide_scalar, temp, is_value)
# Return the normalized residual. The denominator normalizes by the average magnitude 
# of the measurement and prediction to prevent large currents from dominating the fit.
    if (not np.all(np.isfinite(pred_i))) or np.any(pred_i <= 0.0):
        return bad_guess_penalty(meas_i)
    return (meas_i - pred_i) / (meas_i + pred_i + 1.0e-15)


# %%
################################################################################################################
# Problem 2 Note: Fixed R                                                                                      #
################################################################################################################
###############################################################################
# Problem 2 note: R is fixed by the project handout.
# No opt_r function is needed because only n is optimized.
###############################################################################


# %%
################################################################################################################
# Problem 1: Solve All Bias Points                                                                             #
################################################################################################################
# Solve the circuit at all bias points and print summary statistics about the results.
# This will give us an overview of the diode voltage and current ranges across the sweep, 
# and confirm that the source voltage array is set up correctly. 
src_v_p1 = np.linspace(P1_VDD_MIN, P1_VDD_MAX, P1_VDD_NPTS, dtype=np.float64)
diode_v_p1, diode_i_p1 = solve_current_array(src_v_p1, P1_R, P1_N, P1_T, P1_IS)
print(f'Circuit solved at {len(src_v_p1)} bias points.')
print(f'  Vd range: {diode_v_p1[0]:.4f} V  to  {diode_v_p1[-1]:.4f} V')
print(f'  Id range: {diode_i_p1[0]:.3e} A  to  {diode_i_p1[-1]:.3e} A')
print(f'Source voltage array: {len(src_v_p1)} points')
print(f'  from {src_v_p1[0]:.2f} V  to  {src_v_p1[-1]:.2f} V  step {src_v_p1[1]-src_v_p1[0]:.2f} V')




# %%
################################################################################################################
# Problem 1: Verify KVL Results                                                                                #
################################################################################################################
# Print the results in a formatted table with KVL check. 
# The KVL check should be close to zero at all points if the solver worked correctly. 
print('{:>10}  {:>12}  {:>12}  {:>14}  {:>12}'.format(
    'Vsrc (V)', 'Vd (V)', 'VR (V)', 'Id (A)', 'KVL check'))
print('  ' + '-' * 64)
for vs, vd, curr in zip(src_v_p1, diode_v_p1, diode_i_p1):
    vr      = vs - vd
    kvl_err = vs - vd - curr * P1_R
    print('{:>10.3f}  {:>12.6f}  {:>12.6f}  {:>14.6e}  {:>12.2e}'.format(
        vs, vd, vr, curr, kvl_err))




# %%
################################################################################################################
# Problem 1 Deliverable: Required Plot                                                                         #
################################################################################################################
fig, ax = plt.subplots(figsize=(9, 6)) # create a figure and axis for plotting
# Create boolean mask to filter out non-finite and non-positive current values for plotting.
mask_vd  = np.isfinite(diode_v_p1) & np.isfinite(diode_i_p1) & (diode_i_p1 > 0.0)
# Plot the diode current vs diode voltage on a semilog scale.
ax.semilogy(diode_v_p1[mask_vd], diode_i_p1[mask_vd],
            linewidth=2.2, marker='s', markersize=6,
            markerfacecolor='white', markeredgewidth=1.4,
            label='log(Id) vs diode voltage') # plot Id vs diode voltage on a semilog scale
# Set axis labels, title, legend, and grid. The title includes the key parameters for reference.
ax.set_xlabel('Diode Voltage Vd (V)', fontsize=12) 
ax.set_ylabel('Diode Current Id (A), log scale', fontsize=12)
ax.set_title(
    'Problem 1: Nonlinear Diode Circuit\n'
    f'Is={P1_IS:.0e} A, n={P1_N}, R={P1_R/1e3:.0f} kOhm, T={P1_T:.0f} K',
    fontsize=13, fontweight='bold') # set the title with parameters
ax.legend(fontsize=10, framealpha=0.95)
ax.grid(True, which='major', linestyle='-',  linewidth=0.6, alpha=0.65)
ax.grid(True, which='minor', linestyle='--', linewidth=0.4, alpha=0.45)
# Set the y-axis limits to focus on the range of interest and prevent extreme values from dominating the plot.
ax.set_ylim(bottom=1e-12)
fig.tight_layout()
plt.savefig('problem1_plot.png', dpi=180)
plt.show()
print('Problem 1 complete.')


# %%
################################################################################################################
# Problem 2: Load DiodeIV Dataset                                                                              #
################################################################################################################
# report §7 (Low): check file existence before loading
# Try the current working directory first, then the script directory if available.
candidate_paths = [Path.cwd() / 'DiodeIV.txt']
if '__file__' in globals():
    candidate_paths.insert(0, Path(__file__).resolve().parent / 'DiodeIV.txt') # also check the script directory if running from a file
# This approach ensures that the code can find the data file whether it's run 
# from an interactive environment (where __file__ may not be defined) or from a script. 
# It also provides a clear error message if the file is not found in either location.
data_path = None
for candidate in candidate_paths:
    if candidate.exists():
        data_path = candidate
        break
# If the file is not found in either location, raise a FileNotFoundError with a clear message.
if data_path is None:
    raise FileNotFoundError('DiodeIV.txt not found in the current working directory or script directory')
# If the file is found, print the path for confirmation.
print(f'Found data file at: {data_path}')  
# load the measured I-V data - must use float64 per project spec
data         = np.loadtxt(data_path, dtype=np.float64)
source_v     = data[:, 0]   # source voltage array (V)
meas_diode_i = data[:, 1]   # measured diode current array (A)
# After loading the data, we print summary statistics about the loaded data to 
# confirm that it was read correctly and to understand the range of voltages and currents we are working with.
print(f'Data loaded from {data_path.name}')
print(f'  number of points : {len(source_v)}')
print(f'  voltage range    : {source_v[0]:.2f} V  to  {source_v[-1]:.2f} V')
print(f'  current range    : {meas_diode_i[0]:.4e} A  to  {meas_diode_i[-1]:.4e} A')




# %%
################################################################################################################
# Problem 2: Known Parameter Report                                                                            #
################################################################################################################
# Report the known parameters from the project handout for Problem 2.
print('Known parameters from the project handout:')
print(f'  Area = {P2_AREA:.3e} m^2')
print(f'  T    = {P2_T:.3f} K')
print(f'  Vt   = {KB * P2_T / Q * 1e3:.4f} mV')




# %%
################################################################################################################
# Problem 2: Fixed Parameters and Starting Guess                                                               #
################################################################################################################
# Report the fixed parameters and the initial guess for the unknown parameter optimized in Problem 2. 
phi_val = P2_PHI
n_val   = P2_N_INIT
r_val   = P2_R
# This initial guess is critical for the convergence of the optimization algorithm.
print('Fixed parameters and starting guess:')
print(f'  phi = {phi_val:.6f} eV')
print(f'  n   = {n_val:.6f}')
print(f'  R   = {r_val:.6f} Ohm')


# %%
################################################################################################################
# Problem 2: Start n Optimization                                                                              #
################################################################################################################
# Optimize only the ideality factor n as required in Problem 2.
print('Optimizing ideality factor n only:')


# %%
################################################################################################################
# Problem 2: Run leastsq for n                                                                                 #
################################################################################################################
# Initialize variables for the optimization. We optimize n while holding phi and R fixed.
avg_err    = np.inf
iteration  = 1
last_ier_n = None

with warnings.catch_warnings():
    warnings.simplefilter('ignore', RuntimeWarning)
    n_opt, cov_n, info_n, mesg_n, ier_n = optimize.leastsq(
        opt_n, n_val,
        args=(r_val, phi_val, P2_AREA, P2_T, source_v, meas_diode_i),
        full_output=True,
        maxfev=400,
    )

n_val      = float(n_opt[0])
last_ier_n = ier_n
if DEBUG_LEASTSQ:
    print(f'  n   ier={ier_n} mesg={mesg_n}')

residuals = opt_n(n_val, r_val, phi_val, P2_AREA, P2_T, source_v, meas_diode_i)
avg_err   = float(np.sum(np.abs(residuals)) / len(residuals))

print(f'  n_opt = {n_val:.6f}')
print(f'  Average normalized residual = {avg_err:.6e}')


# %%
################################################################################################################
# Problem 2: Check Convergence                                                                                 #
################################################################################################################
# After the optimization, we check for convergence and report the results.
if avg_err <= FIT_TOL_AVG_ERR:
    print('Converged by average residual.')

# Finally, we print the convergence status of the least squares optimization step.
if last_ier_n is not None:
    if last_ier_n in (1, 2, 3, 4):
        print(f'Final leastsq(n) ier = {last_ier_n}  (converged successfully)')
    else:
        print(f'WARNING: final leastsq(n) ier = {last_ier_n}  (may not have converged)')


# %%
################################################################################################################
# Problem 2: Compute Final Model Predictions                                                                   #
################################################################################################################
# With the final optimized n value, we compute the predicted 
# diode current across the source voltage sweep and print a confirmation message.
is_final = compute_is(P2_AREA, P2_T, phi_val)
diode_v_model, model_i = solve_current_array(source_v, r_val, n_val, P2_T, is_final)
resid_final = opt_n(n_val, r_val, phi_val, P2_AREA, P2_T, source_v, meas_diode_i)
print('Final model predictions computed.')


# %%
################################################################################################################
# Problem 2: Final Parameter Report                                                                            #
################################################################################################################
# Print the final optimized parameter and some derived quantities for interpretation.
print('Final parameter values:')
print(f'  phi = {phi_val:.6f} eV  (fixed)')
print(f'  n   = {n_val:.6f}      (optimized)')
print(f'  R   = {r_val:.6f} Ohm (fixed)')
print()
print('Derived quantities:')
print(f'  Is  = {is_final:.6e} A')
print(f'  nVt = {n_val * KB * P2_T / Q * 1e3:.4f} mV')


# %%
################################################################################################################
# Problem 2: Goodness-of-Fit Metrics                                                                           #
################################################################################################################
# Report the goodness of fit metrics to evaluate how well the model matches the measured data.
# We compute the absolute error and relative error between the model predictions and the measurements,
# and report the average normalized residual, mean absolute error, max absolute error, and mean relative error.
abs_err = np.abs(model_i - meas_diode_i)
rel_err = abs_err / (meas_diode_i + 1.0e-20)
# The average normalized residual is the average of the absolute value of the residuals used in the optimization,
# which is a measure of how well the model fits the data across the entire range, normalized by the magnitude of the measurements and predictions.
avg_err = float(np.sum(np.abs(resid_final)) / len(resid_final))
print('Goodness of fit:')
print(f'  Average normalized residual = {avg_err:.6e}')
print(f'  Mean absolute error         = {np.mean(abs_err):.6e} A')
print(f'  Max absolute error          = {np.max(abs_err):.6e} A')
print(f'  Mean relative error         = {np.mean(rel_err) * 100.0:.4f} %')




# %%
################################################################################################################
# Problem 2: Final Summary Table                                                                               #
################################################################################################################
# Finally, we print a summary table of the final parameter values 
# and some key derived quantities for easy reference.
# This table provides a clear overview of the results of the optimization and 
# allows for easy comparison with known values or expectations.
print(f'{"Parameter":<25}  {"Value":>14}  {"Units":<6}')
print('-' * 48)
print(f'  {"phi (fixed)":<23}  {phi_val:>14.6f}  eV')
print(f'  {"n (optimized)":<23}  {n_val:>14.6f}  --')
print(f'  {"R (fixed)":<23}  {r_val:>14.4f}  Ohm')
print(f'  {"Is (saturation current)":<23}  {is_final:>14.6e}  A')
print(f'  {"nVt (scaled therm. volt)":<23}  {n_val*KB*P2_T/Q*1e3:>14.4f}  mV')


# %%
################################################################################################################
# Problem 2 Deliverable: Required Plot                                                                         #
################################################################################################################
fig1, ax1 = plt.subplots(figsize=(9, 6)) # create a figure and axis for plotting the fit results
# Create boolean masks to filter out non-finite and non-positive current values for plotting the measured data and model predictions. 
mask_meas  = np.isfinite(source_v) & np.isfinite(meas_diode_i) & (meas_diode_i > 0.0)
mask_model = np.isfinite(source_v) & np.isfinite(model_i) & (model_i > 0.0)
# Plot the measured data and the model fit on a semilog scale. 
# The measured data is plotted with markers, while the model fit is plotted with a line. 
# The legend includes the final optimized parameter for reference.
ax1.semilogy(source_v[mask_meas], meas_diode_i[mask_meas],
             linestyle='None', marker='o', markersize=7,
             markerfacecolor='white', markeredgewidth=1.6,
             label='Measured diode current')
ax1.semilogy(source_v[mask_model], model_i[mask_model],
             linewidth=2.4,
             label=f'Calculated diode current: n={n_val:.4f}')
# Set axis labels, title, legend, and grid. The title includes the key parameters for reference.
ax1.set_xlabel('Source Voltage Vsrc (V)', fontsize=12)
ax1.set_ylabel('Diode Current Id (A)', fontsize=12)
ax1.set_title(
    'Problem 2: Measured and Calculated Diode Current\n'
    f'A={P2_AREA:.0e} m^2, T={P2_T:.0f} K',
    fontsize=13, fontweight='bold')
ax1.legend(fontsize=10, framealpha=0.95)
ax1.grid(True, which='major', linestyle='-',  linewidth=0.6, alpha=0.65)
ax1.grid(True, which='minor', linestyle='--', linewidth=0.4, alpha=0.45)
# report §6 (Low): set y-floor to avoid log(0) rendering issues
ax1.set_ylim(bottom=1e-16)
fig1.tight_layout()
plt.savefig('problem2_fit_plot.png', dpi=180)
plt.show()


# %%
################################################################################################################
# Completion Message                                                                                           #
################################################################################################################
# Problem 2 deliverable complete.
print('Problem 2 complete.')



