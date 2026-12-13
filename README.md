# DSP Analyzer

**Supervisor:** Prof. Naoufal Raissouni

**Group members:**
- Hamza El Kharaz
- Mohamed El Ouafrassi
- Youssef El Jannous

A small local tool for digital signal processing:

- Unilateral spectrum (with Excel export)
- Bilateral spectrum
- Signal synthesis
- Low-pass filter (LPF)

| File | Description |
|------|-------------|
| `dsp_analyzer_gui.py` | Graphical version (GUI)|
| `dsp_analyzer_cli.py` | Command-line version (CLI)|

## If you have Python

1. Download this project.
2. Install the libraries:

       pip install -r requirements.txt

3. Run one of the two versions:

       python dsp_analyzer_gui.py
       python dsp_analyzer_cli.py

On Linux, the graphical version may also need Tkinter: `sudo apt install python3-tk`

## If you don't have Python (Windows)

Download `DSPAnalyzer.exe` from the **Releases** page of this repository and double-click it. Nothing to install.

## Tip

For exact amplitudes, choose N so that each frequency is a multiple of fs/N.
Example: with fs = 3000 Hz and a 1000 Hz tone, use N = 999 or 3000, not 1000.
