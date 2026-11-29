# %% [markdown]
# # HW1
# 
# **Name:** Dossiya Dakou  
# **Course:** EEE 591: Python for Rapid Engineering Solutions  
# **Assignment:** HW1 
# **Date:** May 20, 2026
# 
# **Academic Integrity Statement:** I used Claude AI to learn more about the concepts and tools needed to complete this assignment, including code structure and debugging guidance. I also reviewed my previous Spring 2026 code to understand related logic and update my new solution. I reviewed and understand the code submitted. I also used the documentation for the relevant libraries to understand how to use the functions correctly.
# 
# chat link : [shared conversation link omitted]
# 

# %%
# Import ast to convert typed list input into a Python list.
import ast                                                   # Safely read Python-style list input


# %% [markdown]
# ## Problem 1: Greatest Common Divisor
# 

# %%
# Compute the GCD of two integers using Euclid's algorithm.
def gcd_two(a, b):                                           # Function for two-number GCD
    a = abs(a)                                               # Use positive magnitude of a
    b = abs(b)                                               # Use positive magnitude of b

    while b != 0:                                            # Continue until remainder becomes zero
        a, b = b, a % b                                      # Apply Euclidean update

    return a                                                 # Return the final GCD


# %%
# Read the integer list for Problem 1.
nums = ast.literal_eval(input("Input a list of integers: ")) # Convert input text to list


# %%
# Start the running GCD.
g = nums[0]                                                  # Start with the first number


# %%
# Reduce the full list to one GCD value.
for value in nums[1:]:                                       # Move through remaining values
    g = gcd_two(g, value)                                    # Update the running GCD


# %%
# Print the required result for Problem 1.
print("The GCD is:", g)                                      # Print final GCD


# %% [markdown]
# ## Problem 2: Prime Number Checker
# 

# %%
# Check whether a value is mathematically an integer.
def is_integer_valued(x):                                    # Function for integer-value check
    return type(x) is int or (type(x) is float and x.is_integer()) # Accept int or integer-valued float


# %%
# Check whether an integer is prime.
def is_prime(n):                                             # Function for prime checking
    if n < 2:                                                # Check numbers below 2
        return False                                         # Numbers below 2 are not prime

    if n == 2:                                               # Check the special even prime
        return True                                          # 2 is the only even prime

    if n % 2 == 0:                                           # Check other even numbers
        return False                                         # Other even numbers are not prime

    divisor = 3                                              # Start with first odd divisor

    while divisor * divisor <= n:                            # Check up to square-root limit
        if n % divisor == 0:                                 # Test exact divisibility
            return False                                     # A divisor means not prime

        divisor += 2                                         # Skip even divisors

    return True                                              # No divisor found, so prime


# %%
# Read the list of values for Problem 2.
values = ast.literal_eval(input("Input a list of integers: ")) # Convert input text to list


# %%
# Test each value and print the result.
for x in values:                                             # Process one value at a time
    if is_integer_valued(x):                                 # Accept int or integer-valued float
        n = int(x)                                           # Convert accepted value to int

        if is_prime(n):                                      # Test primality
            print(f"{n} is a prime")                        # Print prime result
        else:
            print(f"{n} is not a prime")                    # Print non-prime result

    else:
        print(f"{x} is NOT an integer. Skipping ...")        # Skip non-integer values


# %% [markdown]
# ## Problem 3: Riemann-Zeta Function
# 

# %%
# Approximate the Riemann-Zeta function using a finite series.
def zeta_series(s, N):                                       # Function for zeta approximation
    total = 0.0                                              # Initialize running sum

    for n in range(1, N + 1):                                # Sum terms from 1 to N
        total += n ** (-s)                                   # Add one safe zeta-series term

    return total                                             # Return approximate zeta value


# %%
# Read the integer exponent for Problem 3.
s = int(input("Input an integer: "))                         # Read integer exponent


# %%
# Set the number of finite-series terms.
N_terms = 2_000_000                                          # Number of terms in the sum


# %%
# Compute and print the zeta approximation.
if s <= 1:                                                   # Check convergence condition
    print("The Riemann-Zeta series does not converge for s <= 1.") # Stop divergent case
else:
    zeta_value = zeta_series(s, N_terms)                     # Compute finite approximation
    print(f"Zeta({s}) = {zeta_value:.6f} based on {N_terms:,} terms") # Print required output



