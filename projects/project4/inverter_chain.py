# %%
# %%
####################################################################################################
# Project 4: Driving HSPICE from Python                                                            #
#                                                                                                  #
# Name: Dossiya Dakou                                                                              #
# Course: EEE 591: Python for Rapid Engineering Solutions                                          #
# Assignment: Project 4                                                                            #
# Date: June 2026                                                                                  #
#                                                                                                  #
# Academic Integrity / Learning Support:                                                           #
# I did not used AI, I used my own code of spring semester 2026 and made some modifications                           #
#                                                                                                  #
# Assignment requirements applied here:                                                            #
#   - Use Python to drive HSPICE                                                                   #
#   - Generate HSPICE input files for an inverter chain                                            #
#   - Change the capacitive load to 30 pF                                                          #
#   - Sweep integer fan values                                                                     #
#   - Sweep N, the number of inverters                                                             #
#   - Use the same fan multiplier between each pair of consecutive inverters                       #
#   - Print the delay for every fan and N combination tried                                        #
#   - Print the optimal fan, N, and time delay                                                     #
#   - Save the full sweep results to results_sweep.csv                                             #
#   - Do not submit cmoslibrary.lib                                                                #
####################################################################################################

# %%
# %%
####################################################################################################
# Imports                                                                                          #
####################################################################################################
import csv                                                   # save the sweep results to a CSV file
import os                                                    # check files and remove old outputs
import subprocess                                            # run HSPICE from Python

import math                                                  # validate measured delay values

# %%
# %%
####################################################################################################
# Global Constants                                                                                 #
####################################################################################################

# HSPICE executable path.
# This full path was verified on the ASU EECAD server used for the final simulation.
# If this script is run on another server or machine, replace this value with the full
# path to the HSPICE executable available on that system.
HSPICE = "/usr/local/synopsys/hspice_2015.06/hspice/linux64/hspice"

# CMOS model library required by the HSPICE netlist.
# This file must be present in the working directory when the script runs.
# Per the assignment instructions, this library file should not be submitted.
LIBRARY_FILE = "cmoslibrary.lib"

# Output files generated during the sweep.
HSPICE_INPUT_FILE_NAME = "InvChain.sp"
OUTPUT_FILE_NAME = "InvChain.mt0.csv"
RESULTS_FILE_NAME = "results_sweep.csv"

# Circuit and measurement parameters.
VDD = 3.0                                                  # supply voltage in volts
MID_THRESHOLD = 1.5                                        # midpoint voltage used for delay measurement
LOAD_CAP_PF = 30.0                                         # required capacitive load from the project specification, in picofarads
ALPHA = 1.7                                                # PMOS sizing factor relative to NMOS

# Sweep integer fan values.
# fan starts at 2 because each inverter must be larger than the inverter before it.
FAN_MIN = 2                                                # inclusive
FAN_MAX = 7                                                # inclusive

# Sweep odd inverter counts because the required measurement is from a rising input
# transition to a falling output transition at the capacitive load.
N_MIN = 1                                                  # inclusive
N_MAX = 11                                                 # inclusive
N_STEP = 2                                                 # odd values only: 1, 3, 5, 7, 9, 11

# Transient simulation settings.
# The stop time is set long enough to allow slower inverter-chain cases to reach
# the measured midpoint crossing.
TRAN_STEP_NS = 1.0                                         # transient step in ns
TRAN_STOP_NS = 300.0                                       # stop time in ns
TEMP_C = 25.0                                              # simulation temperature in Celsius

# %%
####################################################################################################
# Project Idea                                                                                     #
####################################################################################################
# Python is used as the automation controller.
#
# For each combination of fan and N:
#   1. Python writes a new HSPICE netlist.
#   2. Python runs HSPICE.
#   3. HSPICE measures tphl_inv.
#   4. Python reads tphl_inv from InvChain.mt0.csv.
#   5. Python compares that delay with the current best delay.
#
# The design with the smallest delay is the optimal result from the sweep.
####################################################################################################

# %%
####################################################################################################
# Function: Check Required Files                                                                   #
####################################################################################################
def check_inputs():
    """Check that HSPICE and cmoslibrary.lib are available before starting the sweep."""

    if not os.path.exists(HSPICE):
        raise SystemExit("ERROR: HSPICE not found at:\n{}".format(HSPICE))

    if not os.path.exists(LIBRARY_FILE):
        raise SystemExit("ERROR: {} not found in current directory.".format(LIBRARY_FILE))

# %%
#####################################################################################################
# Function: Remove Old HSPICE Output Files                                                         #
####################################################################################################
def cleanup_outputs():
    """Remove old HSPICE output files before each new simulation so stale measurement data is not reused."""

    old_files = [
        OUTPUT_FILE_NAME,
        "InvChain.mt0",
        "InvChain.lis",
        "InvChain.st0",
        "InvChain.tr0",
        "InvChain.pa0",
        "InvChain.sw0",
        "InvChain.ic0",
    ]

    for name in old_files:
        if os.path.exists(name):
            os.remove(name)

# %%
####################################################################################################
# Function: Build HSPICE Netlist                                                                   #
####################################################################################################
def build_netlist(fan, N):
    """Build the HSPICE inverter-chain netlist for one fan and N combination."""

    netlist = ""

    netlist += "* Automatically generated inverter-chain sweep\n"
    netlist += ".lib 'cmoslibrary.lib' nominal\n\n"

    netlist += ".param pvcc = {}\n".format(VDD)
    netlist += ".param alpha = {}\n".format(ALPHA)
    netlist += ".param fan = {}\n\n".format(fan)

    netlist += ".global vcc! gnd!\n\n"

    netlist += ".subckt inv A Z\n"
    netlist += "  m1 Z A gnd! gnd! nmos w=1.4u l=0.35u AD=0.7p\n"
    netlist += "  m2 Z A vcc! vcc! pmos w=(1.4u*alpha) l=0.35u AD=0.7p*alpha\n"
    netlist += ".ends inv\n\n"

    netlist += "Cload z gnd! {}pF\n\n".format(LOAD_CAP_PF)
    netlist += "Vin a gnd! 0V PWL 0 0NS 1NS {} 20NS {}\n\n".format(VDD, VDD)

    netlist += "Vgnd gnd! 0 DC 0\n"
    netlist += "Vvcc vcc! 0 DC {}V\n\n".format(VDD)

    netlist += ".tran {}NS {}NS\n".format(TRAN_STEP_NS, TRAN_STOP_NS)
    netlist += ".print tran v(a) v(z)\n\n"

    netlist += ".OPTION MEASFORM=3\n"
    netlist += ".OPTION POST\n"
    netlist += ".TEMP {}\n\n".format(TEMP_C)

    # Measure propagation delay from the midpoint of the rising input transition
    # to the midpoint of the falling output transition at the capacitive load.
    netlist += ".measure TRAN tphl_inv TRIG v(a) VAL = {} RISE = 1 ".format(MID_THRESHOLD)
    netlist += "TARG v(z) VAL = {} FALL = 1\n\n".format(MID_THRESHOLD)

    previous_node = "a"

    for i in range(N):
        if i == N - 1:
            output_node = "z"
        else:
            output_node = "n{}".format(i + 1)

        if i == 0:
            multiplier = "1"
        else:
            multiplier = "fan**{}".format(i)

        netlist += "Xinv{} {} {} inv M={}\n".format(
            i + 1,
            previous_node,
            output_node,
            multiplier
        )

        previous_node = output_node

    netlist += ".end\n"

    return netlist

# %%
####################################################################################################
# Function: Write HSPICE Input File                                                                #
####################################################################################################
def write_spice_file(fan, N):
    """Write InvChain.sp for one fan and N combination."""

    netlist = build_netlist(fan, N)

    with open(HSPICE_INPUT_FILE_NAME, "w") as file:
        file.write(netlist)

# %%
####################################################################################################
# Function: Run HSPICE                                                                             #
####################################################################################################
def run_hspice():
    """Run HSPICE for the current InvChain.sp file."""

    cleanup_outputs()

    proc = subprocess.Popen(
        [HSPICE, HSPICE_INPUT_FILE_NAME],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        universal_newlines=True
    )

    out, err = proc.communicate()

    return proc.returncode, out, err

# %%
####################################################################################################
# Function: Extract Measured Delay                                                                 #
####################################################################################################
def extract_tphl():
    """Extract the measured propagation delay from the HSPICE .mt0.csv output file. Return None if no valid measurement exists."""

    if not os.path.exists(OUTPUT_FILE_NAME):
        return None

    try:
        cleaned_lines = []

        with open(OUTPUT_FILE_NAME, "r", newline="") as file:
            for line in file:
                line = line.strip()

                if line == "":
                    continue

                if line.startswith("$"):
                    continue

                cleaned_lines.append(line)

        # Match the professor starter-code logic:
        # skip the first 3 non-comment lines, then read the measurement header and data.
        rows = list(csv.reader(cleaned_lines[1:]))

        if len(rows) < 2:
            return None

        header = [col.strip().lower() for col in rows[0]]

        if "tphl_inv" not in header:
            return None

        tphl_index = header.index("tphl_inv")

        for row in rows[1:]:
            if len(row) <= tphl_index:
                continue

            value = row[tphl_index].strip()

            if value == "":
                return None

            if value.lower() == "failed":
                return None

            try:
                delay = float(value)
            except Exception:
                return None

            if not math.isfinite(delay) or delay <= 0:
                return None

            return delay

        return None

    except Exception:
        return None


def append_result(results_file, fan, N, delay):
    """Append one fan and N result to the CSV results file."""

    write_header = not os.path.exists(results_file)

    with open(results_file, "a", newline="") as file:
        writer = csv.writer(file)

        if write_header:
            writer.writerow(["fan", "num_inverters", "tphl", "status"])

        if delay is None:
            writer.writerow([fan, N, "", "FAILED"])
        else:
            writer.writerow([fan, N, "{:.6e}".format(delay), "OK"])

# %%
####################################################################################################
# Main Program                                                                                     #
####################################################################################################
def main():
    """Run the full fan and N sweep, then print the best result."""

    check_inputs()

    fan_list = list(range(FAN_MIN, FAN_MAX + 1))
    inverter_list = list(range(N_MIN, N_MAX + 1, N_STEP))

    min_delay = float("inf")
    optimal_fan = None
    optimal_N = None

    if os.path.exists(RESULTS_FILE_NAME):
        os.remove(RESULTS_FILE_NAME)

    for N in inverter_list:
        for fan in fan_list:
            write_spice_file(fan, N)
            return_code, out, err = run_hspice()

            if return_code != 0:
                print("fan = {}, num_inverters = {}, tphl = FAILED".format(fan, N))
                print(out)
                print(err)
                append_result(RESULTS_FILE_NAME, fan, N, None)
                continue

            tphl = extract_tphl()

            if tphl is None:
                print("fan = {}, num_inverters = {}, tphl = FAILED".format(fan, N))
                append_result(RESULTS_FILE_NAME, fan, N, None)
                continue

            print("fan = {}, num_inverters = {}, tphl = {:.3e}".format(fan, N, tphl))
            append_result(RESULTS_FILE_NAME, fan, N, tphl)

            if tphl < min_delay:
                min_delay = tphl
                optimal_fan = fan
                optimal_N = N

    print("\nBest values were:")

    if optimal_fan is None:
        print("  No valid result was found.")
    else:
        print("  fan = {}".format(optimal_fan))
        print("  num_inverters = {}".format(optimal_N))
        print("  tphl = {:.3e}".format(min_delay))
        print("  full sweep saved to {}".format(RESULTS_FILE_NAME))

# %%
####################################################################################################
# Start Program                                                                                    #
####################################################################################################
main()
