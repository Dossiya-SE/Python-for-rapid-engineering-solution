# %%
################################################################################
# Name: Dossiya Dakou                                                          #
# Course: EEE 591                                                              #
# Assignment: Homework 4                                                       #
# Date: May 30, 2026                                                           #
#                                                                              #
# Program goal:                                                                #
#   Build a GUI that runs a Monte Carlo retirement-wealth simulation.          #
#   The program displays the average wealth at retirement and plots all runs.  #
#                                                                              #
# Engineering requirements:                                                    #
#   N = 50 years                                                               #
#   M = 15 Monte Carlo runs                                                    #
#   Start with $0 in year 0                                                    #
#   Contributions stop at or before retirement                                 #
#   Withdrawals start the year after retirement                                #
#   Wealth cannot go below $0                                                  #
#                                                                              #
# Academic integrity note:                                                     #
# I did not use AI but I used my sprint semester code to guide my development. #
################################################################################


# %%
################################################################################
# Import libraries                                                             #
#                                                                              #
# tkinter / ttk: GUI widgets                                                   #
# numpy: Monte Carlo noise and array calculations                              #
# matplotlib: embedded plot inside the GUI                                     #
# ttkbootstrap: optional modern Tk theme; standard tkinter is used if missing  #
################################################################################

import tkinter as tk
from tkinter import ttk

import numpy as np

import matplotlib
matplotlib.use("TkAgg", force=True)      # required for embedding plots in Tkinter

from matplotlib.figure import Figure
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg, NavigationToolbar2Tk
from matplotlib.ticker import StrMethodFormatter

try:
    import ttkbootstrap as tb
    HAS_TTKBOOTSTRAP = True
except ImportError:
    tb = None
    HAS_TTKBOOTSTRAP = False


# %%
################################################################################
# Assignment constants                                                         #
#                                                                              #
# Keep fixed homework values in one place. This avoids hidden numbers inside   #
# the simulation and makes the program easier to verify.                       #
################################################################################

MAX_YEARS = 50                         # N: total number of years simulated
NUM_RUNS = 15                          # M: number of Monte Carlo runs


# %%
################################################################################
# Default GUI input values                                                     #
#                                                                              #
# These values only pre-fill the interface. The user can replace them before   #
# pressing Calculate.                                                          #
################################################################################

DEFAULT_INPUTS = {
    "mean_return": "6",
    "std_dev_return": "20",
    "yearly_contribution": "10000",
    "years_contribution": "30",
    "years_to_retirement": "40",
    "retirement_spending": "80000",
}


# %%
################################################################################
# GUI colors and fonts                                                         #
#                                                                              #
# Centralized display settings make the interface easier to update without     #
# changing the simulation logic.                                               #
################################################################################

COLORS = {
    "BG": "#f8fafc",
    "CARD": "#ffffff",
    "TEXT": "#0f172a",
    "MUTED": "#64748b",
    "ACCENT": "#2563eb",
    "DANGER": "#dc2626",
    "BORDER": "#cbd5e1",
    "PLOT_BG": "#ffffff",
}

TITLE_FONT = ("Segoe UI", 18, "bold")
SUBTITLE_FONT = ("Segoe UI", 13)
LABEL_FONT = ("Segoe UI", 11)
RESULT_FONT = ("Segoe UI", 16, "bold")
BUTTON_FONT = ("Segoe UI", 11, "bold")


# %%
################################################################################
# Simulation function for one Monte Carlo run                                  #
#                                                                              #
# The function implements the three assignment formulas:                       #
#   1) contribution years:      W[i+1] = W[i]*(1+r/100+noise[i]) + Y           #
#   2) pre-retirement growth:   W[i+1] = W[i]*(1+r/100+noise[i])               #
#   3) retirement spending:     W[i+1] = W[i]*(1+r/100+noise[i]) - S           #
#                                                                              #
# Timing convention:                                                           #
#   Retirement wealth is W[R]. Withdrawals first affect W[R+1].               #
################################################################################

def simulate_one_run(mean_return, std_dev, yearly_contribution,
                     contribution_years, retirement_year, retirement_spending):
    """
    Simulate one possible retirement-wealth path.

    Parameters
    ----------
    mean_return : float
        Average annual return in percent.
    std_dev : float
        Annual return standard deviation in percent.
    yearly_contribution : float
        Dollars contributed each year before contributions stop.
    contribution_years : int
        Number of years with contributions.
    retirement_year : int
        Year index where retirement wealth is measured.
    retirement_spending : float
        Dollars withdrawn each retirement year.

    Returns
    -------
    x_values : numpy.ndarray
        Year values to plot. Ends early if wealth reaches zero.
    y_values : numpy.ndarray
        Wealth values to plot. Never goes below zero.
    wealth_at_retirement : float
        Wealth at W[retirement_year].
    """

    noise = (std_dev / 100.0) * np.random.randn(MAX_YEARS)
    wealth = np.zeros(MAX_YEARS + 1, dtype=float)
    run_out_year = None

    for year in range(MAX_YEARS):
        growth_factor = 1.0 + (mean_return / 100.0) + noise[year]

        if year < contribution_years:
            wealth[year + 1] = wealth[year] * growth_factor + yearly_contribution
        elif year < retirement_year:
            wealth[year + 1] = wealth[year] * growth_factor
        else:
            wealth[year + 1] = wealth[year] * growth_factor - retirement_spending

        if wealth[year + 1] <= 0.0:
            wealth[year + 1] = 0.0
            run_out_year = year + 1
            break

    if run_out_year is None:
        x_values = np.arange(MAX_YEARS + 1)
        y_values = wealth
    else:
        x_values = np.arange(run_out_year + 1)
        y_values = wealth[:run_out_year + 1]

    if run_out_year is not None and run_out_year < retirement_year:
        wealth_at_retirement = 0.0
    else:
        wealth_at_retirement = wealth[retirement_year]

    return x_values, y_values, float(wealth_at_retirement)


# %%
################################################################################
# Monte Carlo driver                                                           #
#                                                                              #
# Run the same model NUM_RUNS times. Each run gets a new random noise array,   #
# so the final result shows a range of possible wealth paths.                  #
################################################################################

def run_monte_carlo(mean_return, std_dev, yearly_contribution,
                    contribution_years, retirement_year, retirement_spending):
    """
    Run all Monte Carlo trials and return data needed by the GUI.
    """

    all_x_values = []
    all_y_values = []
    retirement_wealth_values = []

    for _ in range(NUM_RUNS):
        x_values, y_values, wealth_at_retirement = simulate_one_run(
            mean_return,
            std_dev,
            yearly_contribution,
            contribution_years,
            retirement_year,
            retirement_spending,
        )

        all_x_values.append(x_values)
        all_y_values.append(y_values)
        retirement_wealth_values.append(wealth_at_retirement)

    average_retirement_wealth = float(np.mean(retirement_wealth_values))

    return average_retirement_wealth, all_x_values, all_y_values


# %%
################################################################################
# Read and convert GUI input values                                            #
#                                                                              #
# Years are intentionally converted with int(). Decimal years are rejected so  #
# the model stays consistent with year-by-year simulation.                     #
################################################################################

def read_numeric_inputs(entries):
    """
    Convert GUI text fields into typed simulation inputs.
    """

    mean_return = float(entries["mean_return"].get())
    std_dev = float(entries["std_dev_return"].get())
    yearly_contribution = float(entries["yearly_contribution"].get())
    contribution_years = int(entries["years_contribution"].get())
    retirement_year = int(entries["years_to_retirement"].get())
    retirement_spending = float(entries["retirement_spending"].get())

    return {
        "mean_return": mean_return,
        "std_dev": std_dev,
        "yearly_contribution": yearly_contribution,
        "contribution_years": contribution_years,
        "retirement_year": retirement_year,
        "retirement_spending": retirement_spending,
    }


# %%
################################################################################
# Validate engineering input limits                                            #
#                                                                              #
# Engineering rule: do not silently change invalid user input.                 #
# If a value violates the model assumptions, show a clear message instead.     #
################################################################################

def validate_inputs(values):
    """
    Return None when inputs are valid; otherwise return an error message.
    """

    if values["std_dev"] < 0:
        return "Std Dev Return must be >= 0."

    if values["yearly_contribution"] < 0:
        return "Yearly Contribution must be >= 0."

    if values["retirement_spending"] < 0:
        return "Annual Retirement Spend must be >= 0."

    if values["contribution_years"] < 0 or values["contribution_years"] > MAX_YEARS:
        return f"Years of Contribution must be between 0 and {MAX_YEARS}."

    if values["retirement_year"] < 0 or values["retirement_year"] > MAX_YEARS:
        return f"Years to Retirement must be between 0 and {MAX_YEARS}."

    if values["contribution_years"] > values["retirement_year"]:
        return "Years of Contribution must be <= Years to Retirement."

    return None # No error, inputs are valid


# %%
################################################################################
# Create the main application window                                           #
#                                                                              #
# ttkbootstrap is used only when available. This keeps the file portable on    #
# computers that only have standard tkinter installed.                         #
################################################################################

def create_root_window():
    """
    Create the main window. Use ttkbootstrap when available; otherwise use Tk.
    """

    if HAS_TTKBOOTSTRAP:
        root = tb.Window(themename="flatly")
    else:
        root = tk.Tk()

    root.title("Monte Carlo Retirement Wealth Simulator")
    root.geometry("1400x850")
    root.minsize(1100, 700)
    root.configure(bg=COLORS["BG"])

    return root # Return the root window for later use


# %%
################################################################################
# Configure ttk widget styles                                                  #
#                                                                              #
# Styling is separated from layout so the visual design can be adjusted        #
# without touching the calculation functions.                                  #
################################################################################

def configure_styles(root):
    """
    Configure ttk styles used by the application.
    """

    style = ttk.Style(root)
    style.configure(".", font=LABEL_FONT)
    style.configure("TFrame", background=COLORS["BG"])
    style.configure("TLabel", background=COLORS["BG"], foreground=COLORS["TEXT"])
    style.configure("Muted.TLabel", background=COLORS["BG"], foreground=COLORS["MUTED"])
    style.configure("Result.TLabel", background=COLORS["BG"], foreground=COLORS["ACCENT"], font=RESULT_FONT)
    style.configure("TEntry", padding=8, fieldbackground=COLORS["CARD"], foreground=COLORS["TEXT"])
    style.configure("Primary.TButton", font=BUTTON_FONT, padding=(14, 10))
    style.configure("Danger.TButton", font=BUTTON_FONT, padding=(14, 10))
    style.configure("TLabelframe", background=COLORS["CARD"], borderwidth=1, relief="solid")
    style.configure("TLabelframe.Label", background=COLORS["CARD"], foreground=COLORS["TEXT"], font=SUBTITLE_FONT)


# %%
################################################################################
# Helper function to create labeled input fields                               #
#                                                                              #
# Each input row has one description label and one entry box.                  #
################################################################################

def add_labeled_entry(parent, row, label_text, default_value):
    """
    Add one label-entry pair to the input panel and return the entry widget.
    """

    label = ttk.Label(parent, text=label_text, style="Muted.TLabel")
    label.grid(row=row, column=0, sticky="w", pady=10, padx=(0, 12))

    entry = ttk.Entry(parent, width=24)
    entry.grid(row=row, column=1, sticky="ew", pady=10)
    entry.insert(0, default_value)

    return entry # Return the entry widget for later value retrieval


# %%
################################################################################
# Main layout containers                                                       #
#                                                                              #
# The left panel holds inputs and buttons. The right panel holds the plot.     #
################################################################################

def create_main_layout(root):
    """
    Create the main window layout and return the main containers.
    """

    root.columnconfigure(0, weight=1)
    root.rowconfigure(0, weight=1)

    main = ttk.Frame(root, padding=20)
    main.grid(row=0, column=0, sticky="nsew")
    main.columnconfigure(0, weight=0)
    main.columnconfigure(1, weight=1)
    main.rowconfigure(1, weight=1)

    title = ttk.Label(main, text="Retirement Wealth Simulator", font=TITLE_FONT)
    title.grid(row=0, column=0, columnspan=2, sticky="w", pady=(0, 20))

    controls = ttk.LabelFrame(main, text="Simulation Inputs", padding=20)
    controls.grid(row=1, column=0, sticky="ns", padx=(0, 20), pady=10)
    controls.columnconfigure(0, weight=1)
    controls.columnconfigure(1, weight=1)

    button_frame = ttk.Frame(controls)
    button_frame.grid(row=7, column=0, columnspan=2, sticky="ew", pady=(10, 0))
    button_frame.columnconfigure(0, weight=1)
    button_frame.columnconfigure(1, weight=1)

    plot_frame = ttk.LabelFrame(main, text="Monte Carlo Simulation", padding=20)
    plot_frame.grid(row=1, column=1, sticky="nsew", pady=10)
    plot_frame.columnconfigure(0, weight=1)
    plot_frame.rowconfigure(0, weight=1)

    return main, controls, button_frame, plot_frame  # Return all main containers for later use


# %%
################################################################################
# Create simulation input fields                                               #
#                                                                              #
# The keys in this dictionary are used later by read_numeric_inputs().         #
################################################################################

def create_input_fields(controls):
    """
    Create and return all input entry widgets.
    """

    entries = {
        "mean_return": add_labeled_entry(controls, 0, "Mean Return (%)", DEFAULT_INPUTS["mean_return"]),
        "std_dev_return": add_labeled_entry(controls, 1, "Std Dev Return (%)", DEFAULT_INPUTS["std_dev_return"]),
        "yearly_contribution": add_labeled_entry(controls, 2, "Yearly Contribution ($)", DEFAULT_INPUTS["yearly_contribution"]),
        "years_contribution": add_labeled_entry(controls, 3, "Years of Contribution", DEFAULT_INPUTS["years_contribution"]),
        "years_to_retirement": add_labeled_entry(controls, 4, "Years to Retirement", DEFAULT_INPUTS["years_to_retirement"]),
        "retirement_spending": add_labeled_entry(controls, 5, "Annual Retirement Spend ($)", DEFAULT_INPUTS["retirement_spending"]),
    }

    return entries


# %%
################################################################################
# Result display label                                                         #
#                                                                              #
# The homework requires the retirement result to appear in a label, not in an  #
# entry field.                                                                 #
################################################################################

def create_result_display(controls):
    """
    Create and return the result label and its StringVar.
    """

    result_var = tk.StringVar(value="Average Wealth at Retirement: $0")
    result_label = ttk.Label(
        controls,
        textvariable=result_var,
        style="Result.TLabel",
        anchor="center",
        justify="center",
    )
    result_label.grid(row=6, column=0, columnspan=2, sticky="ew", pady=(30, 15))

    return result_label, result_var  # Return both the label and the StringVar for later updates


# %%
################################################################################
# Style the simulation plot                                                    #
#                                                                              #
# This function is called after every plot refresh because ax.clear() removes  #
# labels, grid settings, and formatting.                                       #
################################################################################

def style_axes(ax):
    """
    Apply consistent engineering-plot formatting.
    """

    ax.set_facecolor(COLORS["PLOT_BG"])
    ax.set_title(f"Monte Carlo Retirement Simulation ({NUM_RUNS} Runs)", fontsize=16, pad=20)
    ax.set_xlabel("Year", fontsize=12)
    ax.set_ylabel("Wealth ($)", fontsize=12)
    ax.yaxis.set_major_formatter(StrMethodFormatter("${x:,.0f}"))
    ax.tick_params(colors=COLORS["TEXT"])
    ax.grid(True, linestyle="--", alpha=0.25)
    ax.margins(x=0.02, y=0.05)

    for spine in ax.spines.values():
        spine.set_color(COLORS["BORDER"])


# %%
################################################################################
# Refresh the plot after each calculation                                      #
#                                                                              #
# If a path reaches zero before year N, its x/y arrays already stop there.     #
################################################################################

def refresh_plot(ax, canvas, figure, all_x_values, all_y_values, retirement_year):
    """
    Clear the old plot and draw the latest Monte Carlo paths.
    """

    ax.clear()
    style_axes(ax)

    for x_values, y_values in zip(all_x_values, all_y_values):
        ax.plot(x_values, y_values, linewidth=2.0, alpha=0.80)

    ax.axvline(retirement_year, linestyle=":", linewidth=1.5, alpha=0.70)
    figure.tight_layout()
    canvas.draw_idle()


# %%
################################################################################
# Matplotlib figure, canvas, and toolbar                                       #
#                                                                              #
# The figure is embedded into the Tkinter interface instead of opening a       #
# separate plotting window.                                                    #
################################################################################

def create_plot_area(plot_frame):
    """
    Create the embedded matplotlib plot and return plotting objects.
    """

    figure = Figure(figsize=(9, 6), dpi=100)
    figure.patch.set_facecolor(COLORS["PLOT_BG"])

    ax = figure.add_subplot(111)
    style_axes(ax)
    figure.tight_layout()

    canvas = FigureCanvasTkAgg(figure, master=plot_frame)
    canvas.get_tk_widget().grid(row=0, column=0, sticky="nsew")

    toolbar_frame = ttk.Frame(plot_frame)
    toolbar_frame.grid(row=1, column=0, sticky="ew", pady=(10, 0))

    toolbar = NavigationToolbar2Tk(canvas, toolbar_frame)
    toolbar.update()

    return figure, ax, canvas  # Return all objects needed for plotting


# %%
################################################################################
# GUI result-message helper                                                    #
#                                                                              #
# One helper keeps success and error messages visually consistent.             #
################################################################################

def set_result_message(result_label, result_var, message, color_key):
    """
    Update the result label text and color.
    """

    result_label.configure(foreground=COLORS[color_key])
    result_var.set(message)


# %%
################################################################################
# Calculate button callback                                                    #
#                                                                              #
# This function connects the GUI to the engineering model. It reads inputs,    #
# validates them, runs the Monte Carlo simulation, updates the result label,   #
# and refreshes the plot.                                                      #
################################################################################

def make_calculate_callback(entries, result_label, result_var, ax, canvas, figure):
    """
    Create the callback function used by the Calculate button.
    """
# The outer function is needed to capture the GUI objects in a closure. The inner function is the actual callback that runs when the button is pressed.
    def calculate():
        try:
            values = read_numeric_inputs(entries)
        except ValueError:
            set_result_message(
                result_label,
                result_var,
                "Please enter valid numeric values. Years must be whole numbers.",
                "DANGER",
            )
            return # Stop execution if inputs cannot be converted to numbers

        error_message = validate_inputs(values)
        if error_message is not None:
            set_result_message(result_label, result_var, error_message, "DANGER")
            return # Stop execution if inputs are invalid

        average_wealth, all_x_values, all_y_values = run_monte_carlo(
            values["mean_return"],
            values["std_dev"],
            values["yearly_contribution"],
            values["contribution_years"],
            values["retirement_year"],
            values["retirement_spending"],
        )

        set_result_message(
            result_label,
            result_var,
            f"Average Wealth at Retirement\n${average_wealth:,.2f}",
            "ACCENT",
        )

        refresh_plot(ax, canvas, figure, all_x_values, all_y_values, values["retirement_year"])

    return calculate # Return the inner function as the callback


# %%
################################################################################
# Action buttons                                                               #
#                                                                              #
# The assignment requires Quit and Calculate buttons at the bottom.            #
################################################################################

def create_action_buttons(button_frame, root, calculate_callback):
    """
    Create the Quit and Calculate buttons.
    """

    ttk.Button(
        button_frame,
        text="Quit",
        command=root.destroy,
        style="Danger.TButton",
    ).grid(row=0, column=0, sticky="ew", padx=(0, 8))

    ttk.Button(
        button_frame,
        text="Calculate",
        command=calculate_callback,
        style="Primary.TButton",
    ).grid(row=0, column=1, sticky="ew", padx=(8, 0))


# %%
################################################################################
# Build the complete application                                               #
#                                                                              #
# The build order follows the GUI dependency order: root -> layout -> fields   #
# -> result label -> plot -> callback -> buttons.                              #
################################################################################

def build_app():
    """
    Build the complete GUI application.
    """

    root = create_root_window()
    configure_styles(root)

    main, controls, button_frame, plot_frame = create_main_layout(root)
    entries = create_input_fields(controls)
    result_label, result_var = create_result_display(controls)
    figure, ax, canvas = create_plot_area(plot_frame)

    calculate_callback = make_calculate_callback(
        entries,
        result_label,
        result_var,
        ax,
        canvas,
        figure,
    )

    create_action_buttons(button_frame, root, calculate_callback)

    return root # Return the root window so it can be launched outside this function


# %%
################################################################################
# Run application                                                              #
#                                                                              #
# Close the window before running this cell again.                             #
################################################################################

def main():
    app = build_app()
    app.mainloop()


main() # Run the application



