# Project 4 — CMOS Inverter-Chain Optimization

**Python-driven HSPICE simulation | June 2026**

## Objective

Minimize high-to-low propagation delay for a CMOS inverter chain driving a 30 pF capacitive load.

## Mathematical formulation

```math
(f^*,N^*)=\arg\min_{f\in\{2,\ldots,7\},\,N\in\{1,3,5,7,9,11\}}t_{pHL}(f,N),\qquad M_i=f^{i-1}.
```

Python generates each netlist, invokes HSPICE, extracts the measured delay and selects the minimum over the tested designs. Delay is measured between the rising input and falling output crossings at 1.5 V, with a 3 V supply and 25 °C simulation temperature.

## Results

| Metric | Archived result |
|---|---:|
| Successful simulations | 36/36 |
| Optimal fan multiplier within sweep | 3 |
| Optimal inverter count within sweep | 7 |
| Minimum propagation delay | 0.7174 ns |
| Single-inverter baseline | 64.10 ns |

The evidence-integrity workflow checks all 36 archived design pairs, positive finite delays, agreement with terminal output and the discrete minimum. This verifies archived outputs, not independent HSPICE simulation or a global optimum.

## Resources and execution

[Python source](inverter_chain.py) · [Sweep results](results_sweep.csv) · [Terminal output](output.txt)

Run from this directory with `python inverter_chain.py`. Configure the HSPICE executable path in the script and supply an authorized copy of `cmoslibrary.lib`. Neither HSPICE nor the model library is included. Simulations have not been independently rerun. The script and original output use the submitted assignment logic.
