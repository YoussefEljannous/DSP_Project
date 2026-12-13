#!/usr/bin/env python3
"""DSP analyzer: spectrum analysis, synthesis and low-pass filtering (fully local).

Requirements:  pip install numpy matplotlib scipy openpyxl
Run:           python dsp_analyzer_cli.py

Layout (so that a GUI can import and reuse the first three sections):
  1. Computation  - no input()/print()
  2. Excel export
  3. Plotting     - each helper draws on a Matplotlib Axes you pass in
  4. Command-line input helpers
  5. One function per menu item, and the main loop
"""

import ast
import os

import matplotlib.pyplot as plt
import numpy as np
from openpyxl import Workbook
from scipy import signal

WAVEFORMS = ("sine", "square", "triangle", "sawtooth")

MAX_N = 2_000_000          # keeps memory use reasonable and fits in an Excel sheet
MAX_VALUE = 1e12           # largest accepted frequency, amplitude or sample value
MIN_FS = 1e-3
MAX_EXPR_LENGTH = 500
FILTER_ORDER = 4
FILTER_MIN_N = 3 * (FILTER_ORDER + 1) + 1   # filtfilt needs N > its padding length
FILTER_MIN_FC_RATIO = 1e-3                  # below fs/1000 the (b, a) form loses accuracy


# ----------------------------------------------------------------------------
# 1. Computation
# ----------------------------------------------------------------------------
# Build the time axis of the sampled signal
def time_vector(fs, n):
    """Return n sample instants (s) at sampling frequency fs (Hz)."""
    return np.arange(n) / fs


# Generate a standard waveform (sine, square, triangle, sawtooth)
def generate_waveform(kind, f0, amplitude, t):
    """Sine, square, triangle or sawtooth wave of frequency f0 and peak A."""
    # Position inside the period, rounded so that samples falling exactly on an
    # edge are not pushed to one side or the other by floating-point noise.
    cycles = np.mod(np.round(np.mod(f0 * t, 1.0), 9), 1.0)
    phase = 2 * np.pi * cycles
    if kind == "sine":
        return amplitude * np.sin(phase)
    if kind == "square":
        return amplitude * signal.square(phase)
    if kind == "triangle":
        return amplitude * signal.sawtooth(phase, width=0.5)
    if kind == "sawtooth":
        return amplitude * signal.sawtooth(phase)
    raise ValueError(f"Unknown waveform: {kind}")


_BINARY_OPS = {
    ast.Add: np.add,
    ast.Sub: np.subtract,
    ast.Mult: np.multiply,
    ast.Div: np.divide,
}
_FUNCTIONS = {"cos": np.cos, "sin": np.sin}


# Safely read the x(t) formula typed by the user (no eval)
def parse_expression(text):
    """Parse x(t) and check it against a whitelist. Raises ValueError.

    Allowed: numbers, t, pi, cos(), sin(), + - * / and parentheses.
    Nothing is ever passed to eval() or exec().
    """
    text = text.strip()
    if not text:
        raise ValueError("The expression is empty.")
    if len(text) > MAX_EXPR_LENGTH:
        raise ValueError(f"Expression too long (max {MAX_EXPR_LENGTH} characters).")
    try:
        tree = ast.parse(text, mode="eval").body
    except (SyntaxError, ValueError, RecursionError, MemoryError):
        raise ValueError("Syntax error (check parentheses and write 2*pi, not 2pi).")
    _check_node(tree)
    return tree


# Reject anything in the formula that is not on the allowed list
def _check_node(node):
    if isinstance(node, ast.Constant):
        if type(node.value) not in (int, float) or not abs(node.value) <= MAX_VALUE:
            raise ValueError(f"Only real numbers up to {MAX_VALUE:g} are allowed.")
    elif isinstance(node, ast.Name):
        if node.id not in ("t", "pi"):
            raise ValueError(f"Unknown name '{node.id}' (allowed: t, pi, cos, sin).")
    elif isinstance(node, ast.BinOp) and type(node.op) in _BINARY_OPS:
        _check_node(node.left)
        _check_node(node.right)
    elif isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.UAdd, ast.USub)):
        _check_node(node.operand)
    elif (isinstance(node, ast.Call) and isinstance(node.func, ast.Name)
          and node.func.id in _FUNCTIONS and len(node.args) == 1
          and not node.keywords):
        _check_node(node.args[0])
    else:
        raise ValueError("Only cos, sin, pi, t, numbers, + - * / and () are allowed.")


# Compute the value of one part of the formula
def _eval_node(node, t):
    if isinstance(node, ast.Constant):
        return np.float64(node.value)
    if isinstance(node, ast.Name):
        return t if node.id == "t" else np.float64(np.pi)
    if isinstance(node, ast.BinOp):
        return _BINARY_OPS[type(node.op)](_eval_node(node.left, t),
                                          _eval_node(node.right, t))
    if isinstance(node, ast.UnaryOp):
        value = _eval_node(node.operand, t)
        return -value if isinstance(node.op, ast.USub) else value
    return _FUNCTIONS[node.func.id](_eval_node(node.args[0], t))


# Compute x(t) for every time sample
def evaluate_expression(tree, t):
    """Evaluate a tree returned by parse_expression on the time vector t."""
    with np.errstate(all="ignore"):
        x = _eval_node(tree, t) + np.zeros_like(t)   # also expands constants
    if not np.all(np.isfinite(x)) or np.max(np.abs(x)) > MAX_VALUE:
        raise ValueError("The expression gives infinite, undefined or huge values "
                         "(for example a division by zero at t = 0).")
    return x


# Find the frequencies in the formula (used for the aliasing check)
def expression_frequencies(tree):
    """Return the set of frequencies (Hz) contained in a parsed expression.

    Returns None when they cannot be derived reliably (t outside cos/sin,
    nested modulation, division by a time-varying term, ...).
    """
    with np.errstate(all="ignore"):
        _, freqs = _analyze(tree)
    return freqs


# Walk through the formula and collect its frequencies
def _analyze(node):
    """Return (linear, freqs).

    linear is (a, b) if the node equals a*t + b, otherwise None.
    freqs is the set of frequencies present, or None if unknown.
    """
    if isinstance(node, ast.Constant):
        return (0.0, float(node.value)), {0.0}
    if isinstance(node, ast.Name):
        return ((1.0, 0.0), None) if node.id == "t" else ((0.0, np.pi), {0.0})
    if isinstance(node, ast.UnaryOp):
        linear, freqs = _analyze(node.operand)
        if linear and isinstance(node.op, ast.USub):
            linear = (-linear[0], -linear[1])
        return linear, freqs
    if isinstance(node, ast.Call):
        linear, _ = _analyze(node.args[0])
        if linear is None:
            return None, None
        a, b = linear
        if a == 0:
            return (0.0, float(_FUNCTIONS[node.func.id](b))), {0.0}
        return None, {float(abs(a) / (2 * np.pi))}

    left, f_left = _analyze(node.left)
    right, f_right = _analyze(node.right)
    left_const = left is not None and left[0] == 0
    right_const = right is not None and right[0] == 0
    linear = None
    freqs = None
    if isinstance(node.op, (ast.Add, ast.Sub)):
        sign = 1 if isinstance(node.op, ast.Add) else -1
        if left and right:
            linear = (left[0] + sign * right[0], left[1] + sign * right[1])
        if f_left is not None and f_right is not None:
            freqs = f_left | f_right
    elif isinstance(node.op, ast.Mult):
        if left_const and right:
            linear = (left[1] * right[0], left[1] * right[1])
        elif right_const and left:
            linear = (left[0] * right[1], left[1] * right[1])
        if (f_left is not None and f_right is not None
                and len(f_left) * len(f_right) <= 1000):
            # cos(a)*cos(b) contains a+b and |a-b|
            freqs = {f for x in f_left for y in f_right for f in (x + y, abs(x - y))}
    elif right_const and right[1] != 0:   # division by a constant
        if left:
            linear = (left[0] / right[1], left[1] / right[1])
        freqs = f_left
    return linear, freqs


# Rebuild a signal by adding cosine components
def synthesize(components, t):
    """x(t) = sum of A*cos(2*pi*f*t) for every (f, A) pair."""
    x = np.zeros_like(t)
    for f, a in components:
        # Add one cosine component
        x += a * np.cos(2 * np.pi * f * t)
    return x


# Calculate the unilateral (0 to fs/2) amplitude spectrum
def unilateral_spectrum(x, fs):
    """Frequencies 0..fs/2 (Hz) and amplitudes; a sine of amplitude A reads A."""
    n = len(x)
    # Calculate the spectrum with the FFT and divide by N
    amplitude = np.abs(np.fft.rfft(x)) / n
    # Fold the negative frequencies onto the positive ones. DC, and the Nyquist
    # bin when n is even, have no twin and must not be doubled.
    last = -1 if n % 2 == 0 else None
    # Double the positive frequencies (except DC and Nyquist)
    amplitude[1:last] *= 2
    return np.fft.rfftfreq(n, d=1 / fs), amplitude


# Calculate the bilateral (-fs/2 to fs/2) amplitude spectrum
def bilateral_spectrum(x, fs):
    """Frequencies -fs/2..fs/2 (Hz); a sine of amplitude A reads A/2 at +f and -f."""
    n = len(x)
    # Calculate the spectrum with the FFT, centred on 0 Hz
    amplitude = np.abs(np.fft.fftshift(np.fft.fft(x))) / n
    return np.fft.fftshift(np.fft.fftfreq(n, d=1 / fs)), amplitude


# Apply the Butterworth low-pass filter
def lowpass_filter(x, fs, fc, order=FILTER_ORDER):
    """Zero-phase Butterworth low-pass filter (filtfilt)."""
    # Design the filter
    b, a = signal.butter(order, fc, btype="low", fs=fs)
    # Filter forwards and backwards (no phase shift)
    return signal.filtfilt(b, a, x)


# Check the sampling condition fs > 2*fmax
def aliasing_warning(fmax, fs):
    """Return a warning string if fs <= 2*fmax, otherwise None."""
    # Shannon condition not respected: aliasing
    if fs <= 2 * fmax:
        return (f"WARNING: aliasing! fs = {fs:g} Hz <= 2*fmax = {2 * fmax:g} Hz. "
                "Increase fs above that value.")
    return None


# Find frequencies that will leak (not on an FFT bin)
def off_bin_frequencies(freqs, fs, n):
    """Frequencies below fs/2 that do not fall exactly on an FFT bin."""
    return sorted(f for f in freqs
                  if f < fs / 2 and abs(f * n / fs - np.round(f * n / fs)) > 1e-6)


# ----------------------------------------------------------------------------
# 2. Excel export
# ----------------------------------------------------------------------------
# Save the spectrum to an Excel file
def export_spectrum_to_excel(path, freqs_hz, amplitude):
    """Write the columns Frequency (kHz) and Amplitude to an .xlsx file."""
    workbook = Workbook(write_only=True)
    sheet = workbook.create_sheet("Spectrum")
    sheet.column_dimensions["A"].width = 18
    sheet.column_dimensions["B"].width = 18
    sheet.append(["Frequency (kHz)", "Amplitude"])
    for f, a in zip(freqs_hz / 1000.0, amplitude):
        sheet.append([float(f), float(a)])
    workbook.save(path)


# ----------------------------------------------------------------------------
# 3. Plotting
# ----------------------------------------------------------------------------
# Draw the signal in the time domain
def plot_signal(ax, t, x, title):
    ax.plot(t, x, linewidth=1)
    ax.set_title(title)
    ax.set_xlabel("Time (s)")
    ax.set_ylabel("Amplitude")
    ax.grid(True, alpha=0.3)


# Draw the spectrum as vertical lines
def plot_spectrum(ax, freqs_hz, amplitude, title):
    f_khz = freqs_hz / 1000.0
    ax.vlines(f_khz, 0, amplitude, linewidth=1.5)
    if len(f_khz) <= 200:
        ax.plot(f_khz, amplitude, "o", markersize=3)
    ax.axhline(0, color="black", linewidth=0.8)
    ax.set_title(title)
    ax.set_xlabel("Frequency (kHz)")
    ax.set_ylabel("Amplitude")
    top = np.max(amplitude)
    ax.set_ylim(0, 1.1 * top if top > 0 else 1)
    ax.grid(True, alpha=0.3)


# Show the plot windows
def show_figures():
    """Display all open figures and block until the user closes them."""
    if plt.get_backend().lower() == "agg":
        print("No graphical display is available, so the plots cannot be shown.")
    else:
        print("Close the plot window(s) to continue...")
        plt.show()
    plt.close("all")


# Show the signal and its spectrum
def show_signal_and_spectrum(t, x, freqs, amplitude, signal_title, spectrum_title):
    _, ax = plt.subplots(figsize=(9, 4), num="Signal", layout="constrained")
    plot_signal(ax, t, x, signal_title)
    _, ax = plt.subplots(figsize=(9, 4), num="Spectrum", layout="constrained")
    plot_spectrum(ax, freqs, amplitude, spectrum_title)
    show_figures()


# ----------------------------------------------------------------------------
# 4. Command-line input helpers
# ----------------------------------------------------------------------------
# Ask the user for a valid number
def ask_number(prompt, minimum=-MAX_VALUE, maximum=MAX_VALUE, default=None,
               integer=False):
    """Ask until the user types a number within [minimum, maximum]."""
    while True:
        text = input(prompt).strip()
        if not text and default is not None:
            return default
        try:
            value = int(text) if integer else float(text)
        except ValueError:
            kind = "a whole number" if integer else "a number (use a dot for decimals)"
            print(f"  Please enter {kind}.")
            continue
        if not minimum <= value <= maximum:     # also rejects nan and inf
            print(f"  The value must be between {minimum:g} and {maximum:g}.")
            continue
        return value


# Ask the user to pick one option
def ask_choice(prompt, choices):
    """Ask for one of the choices, typed as its name or its position (1, 2...)."""
    while True:
        text = input(prompt).strip().lower()
        if text in choices:
            return text
        if text.isdecimal() and 1 <= int(text) <= len(choices):
            return choices[int(text) - 1]
        print(f"  Please choose one of: {', '.join(choices)}.")


# Ask a yes/no question
def ask_yes_no(prompt):
    return ask_choice(prompt, ("y", "n")) == "y"


# Ask for the x(t) formula until it is valid
def ask_expression():
    while True:
        text = input("x(t) = ")
        try:
            return text.strip(), parse_expression(text)
        except ValueError as error:
            print(f"  {error}")


# Ask for the sampling frequency and number of samples
def ask_sampling(min_n=2, default_fs=None, default_n=None):
    fs_hint = f" [{default_fs:g}]" if default_fs else ""
    n_hint = f" [{default_n}]" if default_n else ""
    fs = ask_number(f"Sampling frequency fs (Hz){fs_hint}: ",
                    minimum=MIN_FS, default=default_fs)
    n = ask_number(f"Number of samples N{n_hint}: ", minimum=min_n,
                   maximum=MAX_N, default=default_n, integer=True)
    return fs, n


# Print aliasing and leakage warnings
def print_frequency_checks(freqs, fs, n):
    """Print the aliasing warning and a note about spectral leakage."""
    warning = aliasing_warning(max(freqs, default=0), fs)
    if warning:
        print(warning)
    off_bin = off_bin_frequencies(freqs, fs, n)
    if off_bin:
        listed = ", ".join(f"{f:g}" for f in off_bin[:6])
        print(f"Note: {listed} Hz is not a multiple of fs/N = {fs / n:g} Hz, so the "
              "peak leaks into neighbouring bins and reads lower than expected.")


# Ask for all signal settings and generate the signal
def ask_signal(min_n=2):
    """Ask mode, signal, fs and N. Return (t, x, fs, description)."""
    mode = ask_choice("Mode (1 = default, 2 = manual): ", ("default", "manual"))
    if mode == "default":
        kind = ask_choice("Signal type (1 = sine, 2 = square, 3 = triangle, "
                          "4 = sawtooth): ", WAVEFORMS)
        f0 = ask_number("Fundamental frequency f0 (Hz): ", minimum=1e-6)
        amplitude = ask_number("Amplitude A: ", minimum=0)
        fs, n = ask_sampling(min_n)
        t = time_vector(fs, n)
        print_frequency_checks({f0}, fs, n)
        if kind != "sine":
            print(f"Note: a {kind} wave has harmonics without limit; those above "
                  "fs/2 fold back into the spectrum.")
        x = generate_waveform(kind, f0, amplitude, t)
        return t, x, fs, f"{kind} wave, f0 = {f0:g} Hz, A = {amplitude:g}"

    print("Example: 1*cos(2*pi*1000*t) + 2*cos(2*pi*2000*t)")
    text, tree = ask_expression()
    fs, n = ask_sampling(min_n)
    t = time_vector(fs, n)
    while True:
        try:
            x = evaluate_expression(tree, t)
            break
        except ValueError as error:
            print(f"  {error}")
            text, tree = ask_expression()
    freqs = expression_frequencies(tree)
    if freqs is None:
        print("Note: the highest frequency of this expression cannot be determined, "
              "so aliasing is not checked.")
    else:
        print_frequency_checks(freqs, fs, n)
    label = text if len(text) <= 60 else text[:57] + "..."
    return t, x, fs, label


# Ask for a filename and export to Excel
def ask_and_export(freqs, amplitude):
    """Ask for a filename and save the spectrum. A blank name cancels."""
    while True:
        name = input("Excel filename (blank to cancel): ").strip().strip('"')
        if not name:
            print("Export cancelled.")
            return
        if not name.lower().endswith(".xlsx"):
            name += ".xlsx"
        path = os.path.expanduser(name)
        try:
            if os.path.exists(path) and not ask_yes_no(
                    f"'{path}' already exists. Overwrite? (y/n) "):
                continue
            export_spectrum_to_excel(path, freqs, amplitude)
        except (OSError, ValueError) as error:
            print(f"  Could not save the file: {error}")
            continue
        print(f"Saved {len(freqs)} rows to {os.path.abspath(path)}")
        return


# ----------------------------------------------------------------------------
# 5. Menu items
# ----------------------------------------------------------------------------
# Menu 1: unilateral spectrum analyzer
def run_unilateral_analyzer():
    t, x, fs, label = ask_signal()
    freqs, amplitude = unilateral_spectrum(x, fs)
    show_signal_and_spectrum(t, x, freqs, amplitude, f"x(t): {label}",
                             f"Unilateral spectrum: {label}")
    if ask_yes_no("Extract spectrum to Excel? (y/n) "):
        ask_and_export(freqs, amplitude)


# Menu 2: bilateral spectrum analyzer
def run_bilateral_analyzer():
    t, x, fs, label = ask_signal()
    freqs, amplitude = bilateral_spectrum(x, fs)
    show_signal_and_spectrum(t, x, freqs, amplitude, f"x(t): {label}",
                             f"Bilateral spectrum: {label}")


# Menu 3: signal synthesis
def run_synthesis():
    components = []
    for i in range(6):
        f = ask_number(f"f{i} (Hz): ", minimum=0)
        a = ask_number(f"A{i}: ")
        components.append((f, a))
    fs, n = ask_sampling(default_fs=20000.0, default_n=1000)
    print_frequency_checks({f for f, a in components if a != 0}, fs, n)
    t = time_vector(fs, n)
    x = synthesize(components, t)
    freqs, amplitude = unilateral_spectrum(x, fs)
    show_signal_and_spectrum(t, x, freqs, amplitude,
                             "Reconstructed signal x(t)",
                             "Spectrum of the reconstructed signal")


# Menu 4: low-pass filter
def run_lowpass_filter():
    t, x, fs, label = ask_signal(min_n=FILTER_MIN_N)
    lowest, nyquist = fs * FILTER_MIN_FC_RATIO, fs / 2
    while True:
        fc = ask_number(f"Cutoff frequency fc (Hz), {lowest:g} <= fc < {nyquist:g}: ")
        if lowest <= fc < nyquist:
            break
        print(f"  fc must be at least {lowest:g} Hz and below fs/2 = {nyquist:g} Hz.")

    y = lowpass_filter(x, fs, fc)
    freqs, original = unilateral_spectrum(x, fs)
    _, filtered = unilateral_spectrum(y, fs)

    _, axes = plt.subplots(2, 2, figsize=(12, 7), num="Low-pass filter",
                           layout="constrained")
    plot_signal(axes[0, 0], t, x, "Original signal")
    plot_spectrum(axes[0, 1], freqs, original, "Original unilateral spectrum")
    plot_signal(axes[1, 0], t, y, f"Filtered signal (fc = {fc:g} Hz)")
    plot_spectrum(axes[1, 1], freqs, filtered, "Filtered unilateral spectrum")
    # Same vertical scales, so the attenuation can be compared by eye.
    axes[1, 0].sharey(axes[0, 0])
    axes[1, 1].set_ylim(axes[0, 1].get_ylim())
    plt.gcf().suptitle(f"Butterworth low-pass, order {FILTER_ORDER}: {label}")
    show_figures()


MENU = {
    "1": ("Unilateral spectrum analyzer", run_unilateral_analyzer),
    "2": ("Bilateral spectrum analyzer", run_bilateral_analyzer),
    "3": ("Synthesis", run_synthesis),
    "4": ("Low-pass filter", run_lowpass_filter),
}


# Main menu loop
def main():
    try:
        while True:
            print("\n=== DSP Analyzer ===")
            for key, (title, _) in MENU.items():
                print(f"{key} = {title}")
            print("0 = Exit")
            choice = input("Your choice: ").strip()
            if choice == "0":
                break
            if choice not in MENU:
                print("Invalid choice, please enter 0 to 4.")
                continue
            try:
                MENU[choice][1]()
            except MemoryError:
                print("Not enough memory. Try a smaller N.")
    except (KeyboardInterrupt, EOFError):
        print()
    print("Goodbye.")


if __name__ == "__main__":
    main()
