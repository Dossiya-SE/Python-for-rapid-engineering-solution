# %%
################################################################################
# Name: Dossiya Dakou                                                          #
# Course: EEE 419/591                                                          #
# Assignment: Homework 3                                                       #
#                                                                              #                                         
# Modified by: Dossiya Dakou                                                   #
# I did not use AI for this homework                                           #
# I use my code of spring semester 2026 and made some modifications            #
# Program to solve resistor networks with voltage and/or current sources       #
#                                                                              #
# Modified for Homework 3.                                                     #
#                                                                              #
# Engineering goal:                                                            #
#   Read a circuit netlist, build the MNA system A x = b, solve for x,         #
#   and print only the required homework result.                               #
#                                                                              #
# Input file type:                                                             #
#   A text file containing a circuit netlist.                                  #
#   The netlist file should be saved in the same folder as this program.       #
#                                                                              #
# Example netlist-line format:                                                 #
#   ComponentName  FromNode  ToNode  Value                                     #
#                                                                              #
# Example component types:                                                     #
#   R  = resistor                                                              #
#   IS = independent current source                                            #
#   VS = independent voltage source                                            #
#                                                                              #
# Unknown order:                                                               #
#   x = [V1, V2, ..., VN, I_VS1, I_VS2, ...]                                   #
#                                                                              #
# Important:                                                                   #
#   Node 0 is ground and is not included as an unknown voltage.                #
#                                                                              #
# AI usage statement:                                                          #
#   I did not use AI for this homework                                         #
################################################################################


# %%
################################################################################
# Import the libraries and supplied files                                      #
#                                                                              #
# numpy is used to create and store matrices and vectors.                      #
# solve is used to solve the matrix equation A x = b.                          #
# read_netlist is the supplied function that reads the text netlist file.      #
# comp_constants gives names to the component-list positions.                  #
################################################################################

import numpy as np                     # needed for arrays
from numpy.linalg import solve         # needed for matrices
from read_netlist import read_netlist  # supplied function to read the netlist
import comp_constants as COMP          # needed for the common constants


# %%
################################################################################
#  Component list structure                                                    #
#                                                                              #
# The supplied read_netlist() function returns a list of components.           #
#                                                                              #
# Each component uses this structure:                                          #
#   [ Type, Name, i, j, Value ]                                                #
#                                                                              #
# Meaning of each position:                                                    #
#   COMP.TYPE gives the component type.                                        #
#   COMP.NAME gives the component name.                                        #
#   COMP.I    gives the first node.                                            #
#   COMP.J    gives the second node.                                           #
#   COMP.VAL  gives the component value.                                       #
#                                                                              #
# This lets the code use readable names such as comp[COMP.I] instead of        #
# hard-coded numbers such as comp[2].                                          #
################################################################################


# %%
################################################################################
#  Convert a circuit node number to a matrix index                             #
#                                                                              #
# Input:                                                                       #
#   node: circuit node number                                                  #
#                                                                              #
# Output:                                                                      #
#   None if node is ground                                                     #
#   node - 1 if node is not ground                                             #
#                                                                              #
# Reason:                                                                      #
#   Node 0 is ground, so it is not included in the unknown vector x.           #
#   Because node 0 is removed, node 1 becomes matrix index 0.                  #
################################################################################

def node_to_index(node):
    if node == 0:                       # ground node is not part of x
        return None

    return node - 1                     # node 1 maps to index 0


# %%
################################################################################
# How large a matrix is needed for the netlist?                                #
#                                                                              #
# Input:                                                                       #
#   netlist: list of component lists                                           #
#                                                                              #
# Outputs:                                                                     #
#   node_cnt: number of unknown node voltages                                  #
#   volt_cnt: number of voltage sources                                        #
#                                                                              #
# Engineering idea:                                                            #
#   Count the number of unknowns first.                                        #
#   Then create the matrix once with the correct final size.                   #
#                                                                              #
# Matrix size rule:                                                            #
#   size = node_cnt + volt_cnt                                                 #
################################################################################

def get_dimensions(netlist):            # pass in the netlist
    node_cnt = 0                        # largest node number found
    volt_cnt = 0                        # number of voltage sources

    for comp in netlist:                # check every component
        node_cnt = max(node_cnt, comp[COMP.I], comp[COMP.J])

        if comp[COMP.TYPE] == COMP.VS:  # count voltage sources
            volt_cnt += 1

    return node_cnt, volt_cnt


# %%
################################################################################
# Create the empty MNA matrix and RHS vector                                   #
#                                                                              #
# Inputs:                                                                      #
#   node_cnt: number of unknown node voltages                                  #
#   volt_cnt: number of voltage sources                                        #
#                                                                              #
# Outputs:                                                                     #
#   y_add: admittance / MNA matrix A                                           #
#   currents: right-hand-side vector b                                         #
#                                                                              #
# Rule from assignment:                                                        #
#   Do not resize arrays midway.                                               #
#   Create the full matrix and vector once before stamping components.         #
################################################################################

def create_empty_system(node_cnt, volt_cnt):
    size = node_cnt + volt_cnt          # total number of unknowns

    y_add = np.zeros((size, size), float)   # create A matrix
    currents = np.zeros(size, float)        # create b vector

    return y_add, currents


# %%
################################################################################
#         Stamp one resistor                                                   #
#                                                                              #
# Input:                                                                       #
#   y_add: admittance matrix A                                                 #
#   comp: one resistor component                                               #
#                                                                              #
# Output:                                                                      #
#   y_add is modified in place                                                 #
#                                                                              #
# Resistor rule:                                                               #
#   g = 1 / R                                                                  #
#                                                                              #
# If the resistor is connected between two non-ground nodes:                   #
#   A[i,i] += g                                                                #
#   A[j,j] += g                                                                #
#   A[i,j] -= g                                                                #
#   A[j,i] -= g                                                                #
#                                                                              #
# If one side of the resistor is connected to ground, only the non-ground      #
# node receives a diagonal stamp.                                              #
################################################################################

def stamp_resistor(y_add, comp):
    i = comp[COMP.I] - 1                # first node index
    j = comp[COMP.J] - 1                # second node index

    value = comp[COMP.VAL]              # resistor value

    if value == 0:
        raise ValueError("Resistor value cannot be zero.")

    g = 1.0 / value                     # conductance

    if i >= 0:                          # first node is not ground
        y_add[i, i] += g                # add conductance to diagonal

    if j >= 0:                          # second node is not ground
        y_add[j, j] += g                # add conductance to diagonal

    if i >= 0 and j >= 0:               # both nodes are not ground
        y_add[i, j] -= g                # coupling term
        y_add[j, i] -= g                # symmetric coupling term


# %%
################################################################################
#         Stamp one current source                                             #
#                                                                              #
# Input:                                                                       #
#   currents: RHS vector b                                                     #
#   comp: one current-source component                                         #
#                                                                              #
# Output:                                                                      #
#   currents is modified in place                                              #
#                                                                              #
# Current-source convention:                                                   #
#   IS n_from n_to I means current flows from n_from to n_to.                  #
#                                                                              #
# RHS rule:                                                                    #
#   b[n_from] -= I                                                             #
#   b[n_to]   += I                                                             #
#                                                                              #
# Ground node 0 is skipped because it is not an unknown voltage.               #
################################################################################

def stamp_current_source(currents, comp):
    i = comp[COMP.I] - 1                # from-node index
    j = comp[COMP.J] - 1                # to-node index

    value = comp[COMP.VAL]              # current-source value

    if i >= 0:                          # current leaves this node
        currents[i] -= value

    if j >= 0:                          # current enters this node
        currents[j] += value


# %%
################################################################################
#         Stamp one voltage source                                             #
#                                                                              #
# Inputs:                                                                      #
#   y_add: MNA matrix A                                                        #
#   currents: RHS vector b                                                     #
#   comp: one voltage-source component                                         #
#   node_cnt: number of unknown node voltages                                  #
#   volt_num: voltage source number, starting at 0                             #
#                                                                              #
# Output:                                                                      #
#   y_add and currents are modified in place                                   #
#                                                                              #
# Voltage-source convention:                                                   #
#   VS n_plus n_minus V means V(n_plus) - V(n_minus) = V.                      #
#                                                                              #
# MNA idea:                                                                    #
#   A voltage source adds one extra unknown current.                           #
#   That extra current is placed after all node voltages in x.                 #
################################################################################

def stamp_voltage_source(y_add, currents, comp, node_cnt, volt_num):
    i = comp[COMP.I] - 1                # positive terminal index
    j = comp[COMP.J] - 1                # negative terminal index

    value = comp[COMP.VAL]              # voltage-source value

    k = node_cnt + volt_num             # extra row/column for source current

    if i >= 0:                          # positive terminal is not ground
        y_add[i, k] += 1.0              # KCL equation
        y_add[k, i] += 1.0              # voltage constraint equation

    if j >= 0:                          # negative terminal is not ground
        y_add[j, k] -= 1.0              # KCL equation
        y_add[k, j] -= 1.0              # voltage constraint equation

    currents[k] += value                # right side of voltage constraint


# %%
################################################################################
#         Function to stamp the components into the netlist                    #
#                                                                              #
# Inputs:                                                                      #
#   y_add:    admittance / MNA matrix A                                        #
#   netlist:  list of component lists                                          #
#   currents: RHS vector b                                                     #
#   node_cnt: number of unknown node voltages                                  #
#                                                                              #
# Output:                                                                      #
#   total number of rows in the MNA matrix                                     #
#                                                                              #
# Engineering idea:                                                            #
#   Each component contributes a small pattern, called a stamp, to A or b.     #
#   The final system is built by adding all component stamps together.         #
################################################################################

def stamper(y_add, netlist, currents, node_cnt):
    volt_num = 0                        # voltage-source counter

    for comp in netlist:                # handle one component at a time

        if comp[COMP.TYPE] == COMP.R:   # resistor
            stamp_resistor(y_add, comp)

        elif comp[COMP.TYPE] == COMP.IS: # current source
            stamp_current_source(currents, comp)

        elif comp[COMP.TYPE] == COMP.VS: # voltage source
            stamp_voltage_source(y_add, currents, comp, node_cnt, volt_num)
            volt_num += 1               # move to next voltage-source index

        else:
            raise ValueError("Unknown component type.")

    return node_cnt + volt_num          # total number of rows in matrix


# %%
################################################################################
#         Build the complete MNA system                                        #
#                                                                              #
# Input:                                                                       #
#   netlist: list of component lists                                           #
#                                                                              #
# Outputs:                                                                     #
#   y_add: completed MNA matrix A                                              #
#   currents: completed RHS vector b                                           #
#   node_cnt: number of unknown node voltages                                  #
#   volt_cnt: number of voltage sources                                        #
#                                                                              #
# Engineering flow:                                                            #
#   count system size -> create empty system -> stamp components               #
################################################################################

def build_system(netlist):
    node_cnt, volt_cnt = get_dimensions(netlist)     # count unknowns

    y_add, currents = create_empty_system(node_cnt, volt_cnt)

    row_cnt = stamper(y_add, netlist, currents, node_cnt)

    expected_row_cnt = node_cnt + volt_cnt
    if row_cnt != expected_row_cnt:
        raise RuntimeError("Matrix size error while stamping voltage sources.")

    return y_add, currents, node_cnt, volt_cnt


# %%
################################################################################
#          Solve the matrix equation                                           #
#                                                                              #
# Inputs:                                                                      #
#   y_add: matrix A                                                            #
#   currents: vector b                                                         #
#                                                                              #
# Output:                                                                      #
#   x: solution vector                                                         #
#                                                                              #
# Engineering meaning:                                                         #
#   solve(y_add, currents) solves A x = b.                                     #
#                                                                              #
# If the matrix is singular, the circuit may have a missing ground, floating   #
# node, or invalid voltage-source connection.                                  #
################################################################################

def solve_system(y_add, currents):
    try:
        x = solve(y_add, currents)
    except np.linalg.LinAlgError as err:
        raise RuntimeError(
            "The matrix is singular. Check for missing ground, floating nodes, "
            "or an invalid voltage-source connection."
        ) from err

    return x


# %%
################################################################################
#          Calculate the average node voltage                                  #
#                                                                              #
# Inputs:                                                                      #
#   x: solution vector                                                         #
#   node_cnt: number of unknown node voltages                                  #
#                                                                              #
# Output:                                                                      #
#   average node voltage                                                       #
#                                                                              #
# Important:                                                                   #
#   Do not average the voltage-source currents.                                #
#   Only use x[0:node_cnt].                                                    #
################################################################################

def average_node_voltage(x, node_cnt):
    return float(np.mean(x[:node_cnt]))


# %%
################################################################################
# Print the required homework output                                           #
#                                                                              #
# Inputs:                                                                      #
#   x: solution vector                                                         #
#   node_cnt: number of unknown node voltages                                  #
#   volt_cnt: number of voltage sources                                        #
#                                                                              #
# This function is the only place where the final program should print.        #
################################################################################

def print_results(x, node_cnt, volt_cnt):
    avg_voltage = average_node_voltage(x, node_cnt)

    print(f"Vector is {x}")

    if volt_cnt == 0:
        print(
            f"Node voltages' average is {avg_voltage} Volts. "
            "There are no voltage sources in the circuit"
        )
    else:
        print(f"Voltages average is {avg_voltage} Volts")


# %%
################################################################################
#  Main homework program                                                       #                             
#                                                                              #
# File instruction for user:                                                   #
#   When prompted, type the name of a valid netlist .txt file.                 #
#   The file should be in the same folder as this program, unless a full path  #
#   is entered.                                                                #
################################################################################

def main():
    netlist = read_netlist()            # ask for and read the netlist file

    y_add, currents, node_cnt, volt_cnt = build_system(netlist)

    x = solve_system(y_add, currents)   # solve A x = b

    print_results(x, node_cnt, volt_cnt)


# %%
################################################################################
#          Run the homework program                                            #
#                                                                              #
# When this cell runs, read_netlist() will ask for the netlist text file name. #
# Type the name of the .txt netlist file you want to solve.                    #
#                                                                              #
# Final output should only show:                                               #
#   Vector is [...]                                                            #
#   voltage-average message                                                    #
################################################################################

main()



