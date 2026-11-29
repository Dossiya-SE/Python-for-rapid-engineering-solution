# %%

################################################################################################
# Homework M13 - Object-Oriented Calculator Package                                            #
#                                                                                              #
# Name: Dossiya Dakou                                                                          #
# Course: EEE 591: Python for Rapid Engineering Solutions                                      #
# Assignment: Homework M13                                                                     #
# Date: July 5, 2026                                                                           #
# I did not used AI, I used the code of my Sring semester and summer HW4 to do this HW.        #
#                                                                                              #
# Program summary:                                                                             #
# This program builds four calculators using object-oriented programming:                      #
# basic calculator, scientific calculator, graphical calculator, and GUI basic calculator.     #
################################################################################################

# %%

################################################################################################
# Imports                                                                                      #
################################################################################################

import math                         # Provides logarithm, sine, and cosine functions.
import tkinter as tk                # Creates the graphical user interface window.
from tkinter import ttk             # Provides themed GUI widgets.

import matplotlib.pyplot as plt     # Displays the graphical calculator plot.


# %%

################################################################################################
# Basic Calculator Class                                                                       #
################################################################################################

class BasicCalculator:
    """Calculator with addition, subtraction, multiplication, and division."""

    def add(self, first_number, second_number):
        return first_number + second_number       # a + b

    def subtract(self, first_number, second_number):
        return first_number - second_number       # a - b

    def multiply(self, first_number, second_number):
        return first_number * second_number       # a × b

    def divide(self, first_number, second_number):
        if second_number == 0:                    # Prevent undefined division.
            raise ValueError("Division by zero is not allowed.")

        return first_number / second_number       # a / b


# %%

################################################################################################
# Scientific Calculator Class                                                                  #
################################################################################################

class ScientificCalculator(BasicCalculator):
    """Scientific calculator that inherits the basic calculator."""

    LOG_EXP_BASE = 7                              # Unique base for logarithm and exponent.

    def __init__(self, base=LOG_EXP_BASE):
        if base <= 0 or base == 1:                # Logarithm base must be valid.
            raise ValueError("The logarithm base must be positive and different from 1.")

        self.base = base                          # Store the base selected for this calculator.

    def logarithm(self, number):
        if number <= 0:                           # Real logarithms require positive input.
            raise ValueError("Logarithm input must be greater than zero.")

        return math.log(number, self.base)        # log_base(number)

    def exponent(self, number):
        return self.base ** number                # base^number

    def sine(self, angle_radians):
        return math.sin(angle_radians)            # Angle is interpreted in radians.

    def cosine(self, angle_radians):
        return math.cos(angle_radians)            # Angle is interpreted in radians.


# %%

################################################################################################
# Graphical Calculator Class                                                                   #
################################################################################################

class GraphicalCalculator(ScientificCalculator):
    """Graphical calculator that inherits the scientific calculator."""

    X_START = -3                                  # Start of the selected x-axis domain.
    X_END = 9                                     # End of the selected x-axis domain.

    def _prepare_y_values(self, y_values):
        if len(y_values) == 0:                    # A graph needs at least one y-value.
            raise ValueError("The y-value array cannot be empty.")

        return [float(value) for value in y_values]

    def build_x_values(self, number_of_points):
        if number_of_points == 1:
            return [self.X_START]

        step = (self.X_END - self.X_START) / (number_of_points - 1)

        return [
            self.X_START + step * index           # x_i = x_start + i × step
            for index in range(number_of_points)
        ]

    def plot_curve(self, y_values):
        y_values = self._prepare_y_values(y_values)
        x_values = self.build_x_values(len(y_values))

        plt.figure(figsize=(8, 5))
        plt.plot(x_values, y_values, marker="o", linewidth=2)
        plt.title("Graphical Calculator Curve")
        plt.xlabel("Custom x-domain from -3 to 9")
        plt.ylabel("User-provided y-values")
        plt.grid(True, linestyle="--", alpha=0.35)
        plt.tight_layout()
        plt.show()                                # Program continues after the plot is closed.

        return x_values, y_values


# %%

################################################################################################
# GUI Basic Calculator Class                                                                   #
################################################################################################

class BasicCalculatorGUI:
    """Graphical user interface for the basic calculator."""

    DEFAULT_FIRST_VALUE = "18"                    # Default value shown in the first textbox.
    DEFAULT_SECOND_VALUE = "6"                    # Default value shown in the second textbox.

    WINDOW_TITLE = "Dakou GUI Basic Calculator"
    WINDOW_SIZE = "620x430"                       # Larger window to avoid cramped display.

    BACKGROUND_COLOR = "#f4f7fb"                  # GUI background color.
    TEXT_COLOR = "#102a43"                        # Main text color.
    RESULT_COLOR = "#1d4ed8"                      # Result label color.

    def __init__(self):
        self.calculator = BasicCalculator()       # GUI uses BasicCalculator for arithmetic.

        self.root = tk.Tk()
        self.root.title(self.WINDOW_TITLE)
        self.root.geometry(self.WINDOW_SIZE)
        self.root.resizable(True, True)
        self.root.minsize(620, 430)
        self.root.configure(bg=self.BACKGROUND_COLOR)

        self.first_value = tk.StringVar(value=self.DEFAULT_FIRST_VALUE)
        self.second_value = tk.StringVar(value=self.DEFAULT_SECOND_VALUE)
        self.result_value = tk.StringVar(value="Result will appear here")

        self._configure_styles()
        self._build_layout()

    def _configure_styles(self):
        style = ttk.Style(self.root)

        style.configure("TFrame", background=self.BACKGROUND_COLOR)
        style.configure("TLabel", background=self.BACKGROUND_COLOR,
                        foreground=self.TEXT_COLOR, font=("Segoe UI", 11))
        style.configure("Title.TLabel", background=self.BACKGROUND_COLOR,
                        foreground=self.TEXT_COLOR, font=("Segoe UI", 16, "bold"))
        style.configure("Result.TLabel", background=self.BACKGROUND_COLOR,
                        foreground=self.RESULT_COLOR, font=("Segoe UI", 13, "bold"))
        style.configure("TEntry", font=("Segoe UI", 11), padding=6)
        style.configure("TButton", font=("Segoe UI", 10, "bold"), padding=8)

    def _build_layout(self):
        main_frame = ttk.Frame(self.root, padding=28)
        main_frame.pack(fill="both", expand=True)

        title_label = ttk.Label(main_frame, text="Basic Calculator GUI",
                                style="Title.TLabel")
        title_label.grid(row=0, column=0, columnspan=2,
                         sticky="w", pady=(0, 22))

        ttk.Label(main_frame, text="First number").grid(
            row=1, column=0, sticky="w", pady=8, padx=(0, 15)
        )
        ttk.Entry(main_frame, textvariable=self.first_value, width=28).grid(
            row=1, column=1, sticky="ew", pady=8
        )

        ttk.Label(main_frame, text="Second number").grid(
            row=2, column=0, sticky="w", pady=8, padx=(0, 15)
        )
        ttk.Entry(main_frame, textvariable=self.second_value, width=28).grid(
            row=2, column=1, sticky="ew", pady=8
        )

        result_label = ttk.Label(main_frame, textvariable=self.result_value,
                                 style="Result.TLabel")
        result_label.grid(row=3, column=0, columnspan=2,
                          sticky="ew", pady=(22, 20))

        button_frame = ttk.Frame(main_frame)
        button_frame.grid(row=4, column=0, columnspan=2, sticky="ew")
        button_frame.columnconfigure(0, weight=1)
        button_frame.columnconfigure(1, weight=1)

        button_specs = [
            ("Add", "add", 0, 0),
            ("Subtract", "subtract", 0, 1),
            ("Multiply", "multiply", 1, 0),
            ("Divide", "divide", 1, 1),
        ]

        for button_text, operation, row, column in button_specs:
            ttk.Button(
                button_frame,
                text=button_text,
                command=lambda selected_operation=operation:
                self._calculate(selected_operation),
            ).grid(row=row, column=column, sticky="ew", padx=8, pady=8)

    def _read_numbers(self):
        first_number = float(self.first_value.get())     # Convert first input to float.
        second_number = float(self.second_value.get())   # Convert second input to float.

        return first_number, second_number

    def _calculate(self, operation):
        try:
            first_number, second_number = self._read_numbers()

            operation_method = getattr(self.calculator, operation)
            result = operation_method(first_number, second_number)

            self.result_value.set(f"Result: {result}")   # Display result in the GUI label.

        except ValueError as error:
            self.result_value.set(str(error))            # Display input or division errors.

    def run(self):
        self.root.update()                               # Refresh the GUI before displaying it.
        self.root.deiconify()                            # Make sure the window is not minimized.
        self.root.lift()                                 # Bring the GUI window to the front.
        self.root.attributes("-topmost", True)           # Temporarily keep the GUI above other windows.
        self.root.after(500, lambda: self.root.attributes("-topmost", False))
        self.root.focus_force()                          # Give keyboard focus to the GUI window.
        self.root.mainloop()                             # Start the GUI event loop.


# %%
################################################################################################
# Calculator Demonstrations                                                                    #
################################################################################################

def demonstrate_basic_calculator():
    basic_calculator = BasicCalculator()
    result = basic_calculator.add(12, 8)           # Example: 12 + 8

    print("Basic calculator sample:", result)


def demonstrate_scientific_calculator():
    scientific_calculator = ScientificCalculator()
    result = scientific_calculator.logarithm(49)  # Example: log base 7 of 49

    print("Scientific calculator sample:", result)


def demonstrate_graphical_calculator():
    graphical_calculator = GraphicalCalculator()

    y_values = [4, 9, 7, 12, 18, 15, 21]
    x_values, plotted_y_values = graphical_calculator.plot_curve(y_values)

    print("Graphical calculator sample: plotted",
          len(plotted_y_values), "points")


# %%

################################################################################################
# Main Program                                                                                 #
################################################################################################

def main():
    demonstrate_basic_calculator()
    demonstrate_scientific_calculator()
    demonstrate_graphical_calculator()

    gui_calculator = BasicCalculatorGUI()
    gui_calculator.run()


if __name__ == "__main__":
    main()



