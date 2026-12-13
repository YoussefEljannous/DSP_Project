#!/usr/bin/env python3
"""DSP Spectrum Analyzer - a fully local Tkinter desktop application.

Tabs: unilateral spectrum, bilateral spectrum, synthesis, low-pass filter.
"""

import ast
import math
import tkinter as tk
from tkinter import filedialog, messagebox, ttk

import numpy as np
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg, NavigationToolbar2Tk
from matplotlib.figure import Figure
from openpyxl import Workbook
from scipy.signal import butter, filtfilt

APP_TITLE = "DSP Spectrum Analyzer"
SIGNAL_TYPES = ("sine", "square", "triangle", "sawtooth")
MAX_SAMPLES = 1_000_000
MAX_AMPLITUDE = 1e100
MAX_EXPRESSION_LENGTH = 500
FILTER_ORDER = 4


# ---------------------------------------------------------------------------
# Input parsing
# ---------------------------------------------------------------------------
# Convert a text field to a valid number
def parse_float(text, name, minimum=None, strict=False):
    """Convert text to a finite float, optionally bounded from below."""
    try:
        value = float(text.strip())
    except ValueError:
        raise ValueError(f"{name} must be a number (got '{text.strip()}').") from None
    if not math.isfinite(value) or abs(value) > MAX_AMPLITUDE:
        raise ValueError(f"{name} must be a finite number of reasonable size.")
    if minimum is not None and (value < minimum or (strict and value == minimum)):
        relation = "greater than" if strict else "at least"
        raise ValueError(f"{name} must be {relation} {minimum:g}.")
    return value


# Check the sampling frequency and number of samples
def parse_sampling(fs_text, n_text):
    """Validate the sampling frequency and the number of samples."""
    fs = parse_float(fs_text, "Sampling frequency fs", 0, strict=True)
    try:
        n = int(n_text.strip())
    except ValueError:
        raise ValueError("Number of samples N must be a whole number.") from None
    if not 2 <= n <= MAX_SAMPLES:
        raise ValueError(f"N must be between 2 and {MAX_SAMPLES:,}.")
    return fs, n


# ---------------------------------------------------------------------------
# Safe expression evaluation (no eval): walk a whitelisted syntax tree
# ---------------------------------------------------------------------------
FUNCTIONS = {"cos": np.cos, "sin": np.sin}
OPERATORS = {ast.Add: np.add, ast.Sub: np.subtract,
             ast.Mult: np.multiply, ast.Div: np.divide}


# Safely read the x(t) formula typed by the user (no eval)
def parse_expression(text):
    """Parse x(t) and reject anything outside the allowed grammar."""
    text = text.strip()
    if not text:
        raise ValueError("Enter an expression for x(t).")
    if len(text) > MAX_EXPRESSION_LENGTH:
        raise ValueError(f"Expression is longer than {MAX_EXPRESSION_LENGTH} characters.")
    try:
        tree = ast.parse(text, mode="eval").body
        _validate_node(tree)
    except (SyntaxError, RecursionError, MemoryError):
        raise ValueError("Invalid expression syntax. Check parentheses and write "
                         "every multiplication with '*'.") from None
    return tree


# Reject anything in the formula that is not on the allowed list
def _validate_node(node):
    if isinstance(node, ast.Constant) and type(node.value) in (int, float):
        if not abs(node.value) <= MAX_AMPLITUDE:
            raise ValueError("A number in the expression is too large.")
    elif isinstance(node, ast.Name) and node.id in ("t", "pi"):
        pass
    elif isinstance(node, ast.BinOp) and type(node.op) in OPERATORS:
        _validate_node(node.left)
        _validate_node(node.right)
    elif isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.UAdd, ast.USub)):
        _validate_node(node.operand)
    elif (isinstance(node, ast.Call) and isinstance(node.func, ast.Name)
          and node.func.id in FUNCTIONS and len(node.args) == 1 and not node.keywords):
        _validate_node(node.args[0])
    else:
        raise ValueError("Only t, pi, numbers, cos(), sin(), + - * / and "
                         "parentheses are allowed.")


# Compute the formula on the time samples
def evaluate(node, t):
    """Evaluate a validated syntax tree on the time vector t."""
    if isinstance(node, ast.Constant):
        return np.float64(node.value)
    if isinstance(node, ast.Name):
        return t if node.id == "t" else np.float64(np.pi)
    if isinstance(node, ast.BinOp):
        return OPERATORS[type(node.op)](evaluate(node.left, t), evaluate(node.right, t))
    if isinstance(node, ast.UnaryOp):
        value = evaluate(node.operand, t)
        return np.negative(value) if isinstance(node.op, ast.USub) else value
    return FUNCTIONS[node.func.id](evaluate(node.args[0], t))


# Check whether a part of the formula depends on time
def _uses_t(node):
    return any(isinstance(n, ast.Name) and n.id == "t" for n in ast.walk(node))


# Compute a part of the formula that does not depend on time
def _constant_value(node):
    with np.errstate(all="ignore"):
        return float(evaluate(node, None))


# Get k from a term of the form k*t + c
def _slope(node):
    """Return k if node has the form k*t + c, otherwise None."""
    if not _uses_t(node):
        return 0.0
    if isinstance(node, ast.Name):
        return 1.0
    if isinstance(node, ast.UnaryOp):
        k = _slope(node.operand)
        return None if k is None else (-k if isinstance(node.op, ast.USub) else k)
    if isinstance(node, ast.BinOp):
        left, right = _slope(node.left), _slope(node.right)
        if left is None or right is None:
            return None
        if isinstance(node.op, ast.Add):
            return left + right
        if isinstance(node.op, ast.Sub):
            return left - right
        if isinstance(node.op, ast.Mult):
            if not _uses_t(node.left):
                return _constant_value(node.left) * right
            if not _uses_t(node.right):
                return left * _constant_value(node.right)
        elif not _uses_t(node.right):
            divisor = _constant_value(node.right)
            return left / divisor if divisor else None
    return None


# Find the highest frequency (used for the aliasing check)
def max_frequency(node):
    """Highest frequency (Hz) in the expression, or None if it can't be derived."""
    if not _uses_t(node):
        return 0.0
    if isinstance(node, ast.Call):
        k = _slope(node.args[0])
        return None if k is None else abs(k) / (2 * np.pi)
    if isinstance(node, ast.UnaryOp):
        return max_frequency(node.operand)
    if isinstance(node, ast.BinOp):
        left, right = max_frequency(node.left), max_frequency(node.right)
        if left is None or right is None:
            return None
        if isinstance(node.op, (ast.Add, ast.Sub)):
            return max(left, right)
        if isinstance(node.op, ast.Mult):
            return left + right          # products create sum frequencies
        if not _uses_t(node.right):
            return left
    return None


# ---------------------------------------------------------------------------
# Shared signal processing
# ---------------------------------------------------------------------------
# Build the time axis of the sampled signal
def time_vector(fs, n):
    return np.arange(n) / fs


# Refuse infinite or huge signal values
def check_signal(x):
    if not np.all(np.isfinite(x)) or np.max(np.abs(x)) > MAX_AMPLITUDE:
        raise ValueError("The signal contains infinite, undefined or extremely large "
                         "values (check for division by zero).")
    return x


# Generate a standard waveform (sine, square, triangle, sawtooth)
def standard_signal(kind, f0, amplitude, t):
    """Sine, square, triangle or sawtooth wave with peak value `amplitude`."""
    if kind == "sine":
        return amplitude * np.sin(2 * np.pi * f0 * t)
    # Position within the period, 0..1. Rounding stops edge samples from
    # flipping because of floating-point noise.
    phase = np.mod(np.round(f0 * t, 9), 1.0)
    if kind == "square":
        return amplitude * np.where(phase < 0.5, 1.0, -1.0)
    if kind == "triangle":
        return amplitude * (2 * np.abs(2 * np.mod(phase + 0.75, 1.0) - 1) - 1)
    if kind == "sawtooth":
        return amplitude * (2 * phase - 1)
    raise ValueError(f"Unknown signal type: {kind}")


# Generate the signal from the typed formula
def expression_signal(text, t):
    """Return (samples, highest frequency or None) for a typed expression."""
    tree = parse_expression(text)
    with np.errstate(all="ignore"):
        x = np.broadcast_to(evaluate(tree, t), t.shape).astype(float)
    return check_signal(x), max_frequency(tree)


# Rebuild a signal by adding cosine components
def synthesize(components, t):
    """Sum of A*cos(2*pi*f*t) over (f, A) pairs."""
    x = np.zeros_like(t)
    for frequency, amplitude in components:
        # Add one cosine component
        x += amplitude * np.cos(2 * np.pi * frequency * t)
    return check_signal(x)


# Calculate the unilateral (0 to fs/2) amplitude spectrum
def unilateral_spectrum(x, fs):
    """Frequencies (Hz) and peak amplitudes for 0 <= f <= fs/2."""
    n = len(x)
    # Calculate the spectrum with the FFT and divide by N
    amplitude = np.abs(np.fft.rfft(x)) / n
    # Double every bin that has a negative-frequency twin (not DC, not Nyquist).
    # Double the positive frequencies (except DC and Nyquist)
    amplitude[1:(n + 1) // 2] *= 2
    return np.fft.rfftfreq(n, 1 / fs), amplitude


# Calculate the bilateral (-fs/2 to fs/2) amplitude spectrum
def bilateral_spectrum(x, fs):
    """Frequencies (Hz) and amplitudes for -fs/2 <= f < fs/2."""
    n = len(x)
    frequency = np.fft.fftshift(np.fft.fftfreq(n, 1 / fs))
    # Calculate the spectrum with the FFT, centred on 0 Hz
    amplitude = np.fft.fftshift(np.abs(np.fft.fft(x))) / n
    return frequency, amplitude


# Apply the Butterworth low-pass filter
def lowpass_filter(x, fs, fc):
    """Zero-phase 4th-order Butterworth low-pass filter."""
    if not 0 < fc < fs / 2:
        raise ValueError(f"Cutoff fc must be between 0 and fs/2 = {fs / 2:g} Hz.")
    # Design the filter
    b, a = butter(FILTER_ORDER, fc, btype="low", fs=fs)
    if np.max(np.abs(np.roots(a))) >= 1:
        raise ValueError("fc is too small compared with fs for a stable filter. "
                         "Increase fc or lower fs.")
    pad_length = 3 * max(len(a), len(b))
    if len(x) <= pad_length:
        raise ValueError(f"The filter needs N greater than {pad_length}.")
    # Filter forwards and backwards (no phase shift)
    return check_signal(filtfilt(b, a, x))


# Check the sampling condition fs > 2*fmax
def aliasing_message(fs, fmax):
    """Warning text if fs <= 2*fmax, otherwise None."""
    # No warning when fs > 2*fmax (Shannon condition)
    if fmax is None or fmax <= 0 or fs > 2 * fmax * (1 + 1e-9):
        return None
    return (f"Aliasing: fs = {fs:g} Hz is not greater than 2 x fmax = "
            f"{2 * fmax:g} Hz.\nThe plots may show false frequencies.")


# Save the spectrum to an Excel file
def save_spectrum_xlsx(path, frequency_hz, amplitude):
    workbook = Workbook(write_only=True)
    sheet = workbook.create_sheet("Spectrum")
    sheet.column_dimensions["A"].width = 18
    sheet.column_dimensions["B"].width = 18
    sheet.append(["Frequency (kHz)", "Amplitude"])
    for f, a in zip(frequency_hz, amplitude):
        sheet.append([float(f) / 1000, float(a)])
    workbook.save(path)


# ---------------------------------------------------------------------------
# Shared plotting and widgets
# ---------------------------------------------------------------------------
# Draw the signal in the time domain
def plot_time(ax, t, x, title):
    ax.clear()
    ax.plot(t, x, linewidth=1)
    style_axes(ax, title, "Time (s)")


# Draw the spectrum as vertical lines
def plot_spectrum(ax, frequency_hz, amplitude, title):
    ax.clear()
    ax.vlines(frequency_hz / 1000, 0, amplitude, linewidth=1.5, color="C3")
    ax.set_ylim(0, max(float(np.max(amplitude)) * 1.1, 1e-12))
    style_axes(ax, title, "Frequency (kHz)")


# Set the title, labels and grid of a plot
def style_axes(ax, title, x_label):
    ax.set_title(title)
    ax.set_xlabel(x_label)
    ax.set_ylabel("Amplitude")
    ax.grid(True, alpha=0.3)


class PlotArea(ttk.Frame):
    """A Matplotlib figure with its zoom/pan toolbar, embedded in Tk."""

    # Create the plot area and its zoom toolbar
    def __init__(self, master, rows, columns, titles):
        super().__init__(master)
        self.figure = Figure(figsize=(8, 4), dpi=100, layout="constrained")
        self.axes = [self.figure.add_subplot(rows, columns, i + 1)
                     for i in range(rows * columns)]
        for ax, (title, x_label) in zip(self.axes, titles):
            style_axes(ax, title, x_label)
        self.canvas = FigureCanvasTkAgg(self.figure, master=self)
        self.toolbar = NavigationToolbar2Tk(self.canvas, self, pack_toolbar=False)
        self.toolbar.pack(side="bottom", fill="x")
        self.canvas.get_tk_widget().pack(side="top", fill="both", expand=True)

    # Refresh the plots
    def redraw(self):
        self.toolbar.update()            # reset the zoom history for new data
        self.canvas.draw_idle()


# Create a label with its input box
def labeled_entry(master, label, default, row, column, width=12):
    ttk.Label(master, text=label).grid(row=row, column=column, sticky="e",
                                       padx=(10, 4), pady=3)
    variable = tk.StringVar(value=default)
    entry = ttk.Entry(master, textvariable=variable, width=width)
    entry.grid(row=row, column=column + 1, sticky="w", pady=3)
    return variable, entry


class SignalInputs(ttk.LabelFrame):
    """Signal definition (Default or Manual mode) plus fs and N."""

    # Build the input signal panel
    def __init__(self, master, on_compute):
        super().__init__(master, text="Input signal", padding=6)
        self.mode = tk.StringVar(value="default")

        ttk.Radiobutton(self, text="Default", value="default", variable=self.mode,
                        command=self._update_state).grid(row=0, column=0, sticky="w")
        ttk.Label(self, text="Signal type").grid(row=0, column=1, sticky="e", padx=(10, 4))
        self.kind = tk.StringVar(value=SIGNAL_TYPES[0])
        self.kind_box = ttk.Combobox(self, textvariable=self.kind, values=SIGNAL_TYPES,
                                     state="readonly", width=10)
        self.kind_box.grid(row=0, column=2, sticky="w")
        self.f0, f0_entry = labeled_entry(self, "f0 (Hz)", "200", 0, 3)
        self.amplitude, a_entry = labeled_entry(self, "Amplitude A", "1", 0, 5)

        ttk.Radiobutton(self, text="Manual", value="manual", variable=self.mode,
                        command=self._update_state).grid(row=1, column=0, sticky="w")
        ttk.Label(self, text="x(t) =").grid(row=1, column=1, sticky="e", padx=(10, 4))
        self.expression = tk.StringVar(
            value="1*cos(2*pi*1000*t) + 2*cos(2*pi*2000*t)")
        self.expression_entry = ttk.Entry(self, textvariable=self.expression)
        self.expression_entry.grid(row=1, column=2, columnspan=5, sticky="ew", pady=3)

        self.fs, fs_entry = labeled_entry(self, "fs (Hz)", "20000", 2, 1)
        self.n, n_entry = labeled_entry(self, "N (samples)", "1000", 2, 3)
        ttk.Button(self, text="Compute", command=on_compute).grid(
            row=2, column=6, sticky="w", pady=3)

        self.default_entries = (f0_entry, a_entry)
        for widget in (f0_entry, a_entry, self.expression_entry, fs_entry, n_entry):
            widget.bind("<Return>", lambda _event: on_compute())
        self._update_state()

    # Enable only the fields of the selected mode
    def _update_state(self):
        manual = self.mode.get() == "manual"
        self.kind_box.configure(state="disabled" if manual else "readonly")
        for entry in self.default_entries:
            entry.configure(state="disabled" if manual else "normal")
        self.expression_entry.configure(state="normal" if manual else "disabled")

    # Read the inputs and generate the signal
    def read(self):
        """Validate the fields and generate the signal."""
        fs, n = parse_sampling(self.fs.get(), self.n.get())
        t = time_vector(fs, n)
        note = ""
        if self.mode.get() == "manual":
            x, fmax = expression_signal(self.expression.get(), t)
            if fmax is None:
                note = "Aliasing check not possible for this expression."
        else:
            kind = self.kind.get()
            fmax = parse_float(self.f0.get(), "Fundamental frequency f0", 0, strict=True)
            amplitude = parse_float(self.amplitude.get(), "Amplitude A", 0, strict=True)
            x = check_signal(standard_signal(kind, fmax, amplitude, t))
            if kind != "sine":
                note = f"{kind.title()} wave harmonics above fs/2 fold back (alias)."
        return {"t": t, "x": x, "fs": fs, "n": n, "fmax": fmax, "note": note}


class BaseTab(ttk.Frame):
    """Common error handling, aliasing warning and status line."""

    # Set up what all tabs share
    def __init__(self, master):
        super().__init__(master, padding=8)
        self.status = tk.StringVar(value="Set the inputs and press Compute.")

    # Add the message line at the bottom
    def add_status_line(self):
        label = ttk.Label(self, textvariable=self.status, foreground="#555")
        label.pack(side="bottom", fill="x")
        label.bind("<Configure>",
                   lambda event: label.configure(wraplength=event.width))

    # Run the tab and show errors or aliasing warnings
    def compute(self):
        try:
            data = self.process()
        except (ValueError, ArithmeticError) as error:
            messagebox.showerror("Invalid input", str(error))
            return
        except MemoryError:
            messagebox.showerror("Out of memory", "Please use a smaller N.")
            return
        warning = aliasing_message(data["fs"], data["fmax"])
        resolution = data["fs"] / data["n"]
        parts = [f"Frequency resolution fs/N = {resolution:g} Hz (tones that are not "
                 "a multiple of it leak and read lower).", data["note"],
                 "ALIASING WARNING." if warning else ""]
        self.status.set("  ".join(p for p in parts if p))
        if warning:
            messagebox.showwarning("Aliasing", warning)

    # Each tab defines its own processing here
    def process(self):
        """Read inputs, draw the plots and return fs, n, fmax and note."""
        raise NotImplementedError


# ---------------------------------------------------------------------------
# Tabs
# ---------------------------------------------------------------------------
class UnilateralTab(BaseTab):
    # Build the unilateral spectrum tab
    def __init__(self, master):
        super().__init__(master)
        self.spectrum = None
        self.inputs = SignalInputs(self, self.compute)
        self.inputs.pack(side="top", fill="x")
        self.add_status_line()
        ttk.Button(self, text="Extract", command=self.extract).pack(side="bottom", pady=4)
        self.plots = PlotArea(self, 1, 2, [("Time-domain signal x(t)", "Time (s)"),
                                           ("Unilateral spectrum", "Frequency (kHz)")])
        self.plots.pack(side="top", fill="both", expand=True)

    # Compute and plot the unilateral spectrum
    def process(self):
        data = self.inputs.read()
        self.spectrum = unilateral_spectrum(data["x"], data["fs"])
        plot_time(self.plots.axes[0], data["t"], data["x"], "Time-domain signal x(t)")
        plot_spectrum(self.plots.axes[1], *self.spectrum, "Unilateral spectrum")
        self.plots.redraw()
        return data

    # Export the spectrum to Excel
    def extract(self):
        if self.spectrum is None:
            messagebox.showerror("Nothing to extract", "Press Compute first.")
            return
        path = filedialog.asksaveasfilename(
            title="Save spectrum", defaultextension=".xlsx",
            initialfile="spectrum.xlsx", filetypes=[("Excel workbook", "*.xlsx")])
        if not path:
            return
        try:
            save_spectrum_xlsx(path, *self.spectrum)
        except OSError as error:
            messagebox.showerror("Could not save", f"{error}\n\nIs the file open in Excel?")
            return
        messagebox.showinfo("Saved", f"Spectrum saved to:\n{path}")


class BilateralTab(BaseTab):
    # Build the bilateral spectrum tab
    def __init__(self, master):
        super().__init__(master)
        self.inputs = SignalInputs(self, self.compute)
        self.inputs.pack(side="top", fill="x")
        self.add_status_line()
        self.plots = PlotArea(self, 1, 2, [("Time-domain signal x(t)", "Time (s)"),
                                           ("Bilateral spectrum", "Frequency (kHz)")])
        self.plots.pack(side="top", fill="both", expand=True)

    # Compute and plot the bilateral spectrum
    def process(self):
        data = self.inputs.read()
        plot_time(self.plots.axes[0], data["t"], data["x"], "Time-domain signal x(t)")
        plot_spectrum(self.plots.axes[1], *bilateral_spectrum(data["x"], data["fs"]),
                      "Bilateral spectrum")
        self.plots.redraw()
        return data


class SynthesisTab(BaseTab):
    DEFAULTS = (("200", "1"), ("400", "0.8"), ("600", "0.6"),
                ("800", "0.4"), ("1000", "0.3"), ("1200", "0.2"))

    # Build the synthesis tab
    def __init__(self, master):
        super().__init__(master)
        form = ttk.LabelFrame(self, text="x(t) = \u03a3 Ai\u00b7cos(2\u03c0\u00b7fi\u00b7t)",
                              padding=6)
        form.pack(side="top", fill="x")
        self.pairs = []
        entries = []
        for i, (f_default, a_default) in enumerate(self.DEFAULTS):
            row, column = i % 3, (i // 3) * 4
            f_var, f_entry = labeled_entry(form, f"f{i} (Hz)", f_default, row, column)
            a_var, a_entry = labeled_entry(form, f"A{i}", a_default, row, column + 2)
            self.pairs.append((f_var, a_var))
            entries += [f_entry, a_entry]
        self.fs, fs_entry = labeled_entry(form, "fs (Hz)", "20000", 0, 8)
        self.n, n_entry = labeled_entry(form, "N (samples)", "1000", 1, 8)
        ttk.Button(form, text="Compute", command=self.compute).grid(
            row=2, column=9, sticky="w")
        for entry in entries + [fs_entry, n_entry]:
            entry.bind("<Return>", lambda _event: self.compute())

        self.add_status_line()
        self.plots = PlotArea(self, 1, 2, [("Reconstructed signal x(t)", "Time (s)"),
                                           ("Spectrum of x(t)", "Frequency (kHz)")])
        self.plots.pack(side="top", fill="both", expand=True)

    # Read the (frequency, amplitude) pairs
    def read_components(self):
        """Return the (f, A) pairs; a row with both fields empty is skipped."""
        components = []
        for i, (f_var, a_var) in enumerate(self.pairs):
            f_text, a_text = f_var.get().strip(), a_var.get().strip()
            if not f_text and not a_text:
                continue
            components.append((parse_float(f_text, f"f{i}", 0),
                               parse_float(a_text, f"A{i}")))
        if not components:
            raise ValueError("Enter at least one (frequency, amplitude) pair.")
        return components

    # Synthesize the signal and plot it
    def process(self):
        fs, n = parse_sampling(self.fs.get(), self.n.get())
        components = self.read_components()
        t = time_vector(fs, n)
        x = synthesize(components, t)
        plot_time(self.plots.axes[0], t, x, "Reconstructed signal x(t)")
        plot_spectrum(self.plots.axes[1], *unilateral_spectrum(x, fs), "Spectrum of x(t)")
        self.plots.redraw()
        fmax = max((f for f, a in components if a != 0), default=0)
        return {"fs": fs, "n": n, "fmax": fmax, "note": ""}


class LowPassTab(BaseTab):
    TITLES = [("Original signal", "Time (s)"),
              ("Original unilateral spectrum", "Frequency (kHz)"),
              ("Filtered signal", "Time (s)"),
              ("Filtered unilateral spectrum", "Frequency (kHz)")]

    # Build the low-pass filter tab
    def __init__(self, master):
        super().__init__(master)
        top = ttk.Frame(self)
        top.pack(side="top", fill="x")
        self.inputs = SignalInputs(top, self.compute)
        self.inputs.pack(side="left", fill="x", expand=True)
        box = ttk.LabelFrame(top, text="Butterworth low-pass (order 4)", padding=6)
        box.pack(side="left", fill="y", padx=(8, 0))
        self.fc, fc_entry = labeled_entry(box, "fc (Hz)", "500", 0, 0)
        fc_entry.bind("<Return>", lambda _event: self.compute())
        self.inputs.kind.set("square")

        self.add_status_line()
        self.plots = PlotArea(self, 2, 2, self.TITLES)
        self.plots.pack(side="top", fill="both", expand=True)

    # Filter the signal and compare before and after
    def process(self):
        data = self.inputs.read()
        fc = parse_float(self.fc.get(), "Cutoff frequency fc", 0, strict=True)
        t, x, fs = data["t"], data["x"], data["fs"]
        y = lowpass_filter(x, fs, fc)
        original = unilateral_spectrum(x, fs)
        filtered = unilateral_spectrum(y, fs)
        axes, titles = self.plots.axes, [title for title, _ in self.TITLES]
        plot_time(axes[0], t, x, titles[0])
        plot_spectrum(axes[1], *original, titles[1])
        plot_time(axes[2], t, y, titles[2])
        plot_spectrum(axes[3], *filtered, titles[3])
        # Same vertical scales, so the attenuation is visible at a glance.
        # The limits cover both plots, so filter overshoot is never cut off.
        for before, after in ((axes[0], axes[2]), (axes[1], axes[3])):
            low = min(before.get_ylim()[0], after.get_ylim()[0])
            high = max(before.get_ylim()[1], after.get_ylim()[1])
            before.set_ylim(low, high)
            after.set_ylim(low, high)
        self.plots.redraw()
        return data


# ---------------------------------------------------------------------------
# Application
# ---------------------------------------------------------------------------
class SpectrumAnalyzerApp(tk.Tk):
    # Create the main window and its four tabs
    def __init__(self):
        super().__init__()
        self.title(APP_TITLE)
        width = min(1280, self.winfo_screenwidth() - 60)
        height = min(820, self.winfo_screenheight() - 100)
        self.geometry(f"{width}x{height}")
        self.minsize(min(960, width), min(640, height))

        notebook = ttk.Notebook(self)
        notebook.pack(fill="both", expand=True)
        for tab_class, label in ((UnilateralTab, "Unilateral Spectrum Analyzer"),
                                 (BilateralTab, "Bilateral Spectrum Analyzer"),
                                 (SynthesisTab, "Synthesis"),
                                 (LowPassTab, "Low-Pass Filter")):
            notebook.add(tab_class(notebook), text=label)

    # Show unexpected errors in a popup
    def report_callback_exception(self, exc_type, value, traceback):
        """Show unexpected errors instead of losing them in a windowed .exe."""
        messagebox.showerror("Unexpected error", f"{exc_type.__name__}: {value}")


# Start the application
def main():
    SpectrumAnalyzerApp().mainloop()


if __name__ == "__main__":
    main()
