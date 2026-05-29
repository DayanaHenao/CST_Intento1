import numpy as np 
import matplotlib.pyplot as plt
from scipy.signal import find_peaks



def extract_fft_peaks_parabolic_interpolation(times, signal, dt, n_peaks=6, pad_factor=20, 
                      use_window=True, height_fraction=1e-4,
                      min_distance_bins=20, energy_window=None,
                      title="Fourier spectrum"):
    """Return the strongest FFT peaks of a complex correlator."""
    signal = np.asarray(signal).flatten() 
    N = len(times)
    T = N * dt
    Npad = int(pad_factor * N)
    

    if use_window:
        window = np.kaiser(N, 1) # El 1 es el parámetro beta de la ventana de Kaiser, que controla la forma de la ventana. 

        signal_fft = signal * window
    else:
        signal_fft = signal

    F = np.fft.fft(signal_fft, n=Npad)
    freqs = np.fft.fftfreq(Npad, dt)

    F = np.fft.fftshift(F)
    freqs = np.fft.fftshift(freqs)

    energies = -2.0 * np.pi * freqs
    spectrum = np.abs(F)


    threshold_height = np.max(spectrum) * height_fraction

    print("height_fraction:", height_fraction, type(height_fraction))
    print("threshold_height:", threshold_height)
    print("threshold_height type:", type(threshold_height))
    print("threshold_height shape:", np.shape(threshold_height))
    print("spectrum shape:", spectrum.shape)


    peaks, props = find_peaks(
    spectrum,
    height=float(np.max(spectrum) * height_fraction),
    distance=min_distance_bins,
)

    if len(peaks) == 0:
        print("No peaks found. Try decreasing height_fraction or increasing T.")
        return energies, spectrum, np.array([]), np.array([])

    peak_intensities = spectrum[peaks]
    strongest = np.argsort(peak_intensities)[::-1][:n_peaks]
    selected_peaks = peaks[strongest]

    refined_energies = []
    refined_intensities = []
    for p in selected_peaks:
        if 0 < p < len(spectrum) - 1: 
            y0, y1, y2 = spectrum[p - 1], spectrum[p], spectrum[p + 1]
            denom = y0 - 2.0 * y1 + y2
            delta = 0.0 if abs(denom) < 1e-30 else 0.5 * (y0 - y2) / denom
            dE = energies[1] - energies[0]
            E_refined = energies[p] + delta * dE
            I_refined = y1 - 0.25 * (y0 - y2) * delta
        else:
            E_refined = energies[p]
            I_refined = spectrum[p]
        refined_energies.append(E_refined)
        refined_intensities.append(I_refined)

    refined_energies = np.array(refined_energies)
    refined_intensities = np.array(refined_intensities)

    order = np.argsort(refined_energies)
    refined_energies = refined_energies[order]
    refined_intensities = refined_intensities[order]

    print("T =", T)
    print("FFT grid spacing dE =", 2.0 * np.pi / T)
    print("Strongest FFT peaks:")
    for E, I in zip(refined_energies, refined_intensities):
        print(f"E = {E: .12f}, intensity = {I:.6e}")

    plt.figure(figsize=(9, 5))
    plt.plot(energies, spectrum, lw=1.0)
    plt.scatter(refined_energies, refined_intensities, zorder=5)
    if energy_window is not None:
        plt.xlim(*energy_window)
    plt.xlabel("Energy")
    plt.xlim(-10, 10)
    plt.ylabel("Spectrum intensity")
    plt.title(title)
    plt.grid(True)
    plt.tight_layout()
    plt.show()

    return energies, spectrum, refined_energies, refined_intensities




def extract_fft_peaks_without_parabolic_interpolation(times, signal, dt, n_peaks=6, pad_factor=20, 
                      use_window=True, height_fraction=1e-4,
                      min_distance_bins=20, energy_window=None,
                      title="Fourier spectrum"):
    """Return the strongest FFT peaks of a complex correlator."""
    signal = np.asarray(signal).flatten() 
    N = len(times)
    T = N * dt
    Npad = int(pad_factor * N)
    

    
    if use_window:
        window = np.kaiser(N, 1) 
        
        signal_fft = signal * window
    else:
        signal_fft = signal

    F = np.fft.fft(signal_fft, n=Npad)
    freqs = np.fft.fftfreq(Npad, dt)

    F = np.fft.fftshift(F)
    freqs = np.fft.fftshift(freqs)

    energies = -2.0 * np.pi * freqs
    spectrum = np.abs(F)


    threshold_height = np.max(spectrum) * height_fraction

    print("height_fraction:", height_fraction, type(height_fraction))
    print("threshold_height:", threshold_height)
    print("threshold_height type:", type(threshold_height))
    print("threshold_height shape:", np.shape(threshold_height))
    print("spectrum shape:", spectrum.shape)


    peaks, props = find_peaks(
    spectrum,
    height=float(np.max(spectrum) * height_fraction),
    distance=min_distance_bins,
)

    if len(peaks) == 0:
        print("No peaks found. Try decreasing height_fraction or increasing T.")
        return energies, spectrum, np.array([]), np.array([])

    peak_intensities = spectrum[peaks]
    strongest = np.argsort(peak_intensities)[::-1][:n_peaks]
    selected_peaks = peaks[strongest]

    refined_energies = []
    refined_intensities = []
    
    for p in selected_peaks:
        E_refined = energies[p]
        I_refined = spectrum[p]

        refined_energies.append(E_refined)
        refined_intensities.append(I_refined)

    refined_energies = np.array(refined_energies)
    refined_intensities = np.array(refined_intensities)

    order = np.argsort(refined_energies)
    refined_energies = refined_energies[order]
    refined_intensities = refined_intensities[order]

    print("T =", T)
    print("FFT grid spacing dE =", 2.0 * np.pi / T)
    print("Strongest FFT peaks:")
    for E, I in zip(refined_energies, refined_intensities):
        print(f"E = {E: .12f}, intensity = {I:.6e}")

    plt.figure(figsize=(9, 5))
    plt.plot(energies, spectrum, lw=1.0)
    plt.scatter(refined_energies, refined_intensities, zorder=5)
    if energy_window is not None:
        plt.xlim(*energy_window)
    plt.xlabel("Energy")
    plt.xlim(-10, 10)
    plt.ylabel("Spectrum intensity")
    plt.title(title)
    plt.grid(True)
    plt.tight_layout()
    plt.show()

    return energies, spectrum, refined_energies, refined_intensities


def check_peaks_against_eigenvalues(
    peak_energies,
    H_matrix,
    peak_intensities=None,
    tolerance=None,
    dt=None,
    T=None,
    sort_by="intensity",
    print_results=True
):
    """
    Check whether FFT peak energies correspond to eigenvalues of H_matrix.

    Parameters
    ----------
    peak_energies : array-like
        Energies extracted from the Fourier spectrum.

    H_matrix : ndarray
        Hamiltonian matrix.

    peak_intensities : array-like or None
        Intensities of the peaks. Optional.

    tolerance : float or None
        Matching tolerance. If None, a tolerance is estimated from the FFT
        resolution as half the grid spacing, pi / T.

    dt : float or None
        Time step. Only used for printing diagnostic information.

    T : float or None
        Total time window. If provided and tolerance is None, use pi / T.

    sort_by : str
        "intensity", "energy", or "error".

    print_results : bool
        If True, print a table.

    Returns
    -------
    results : list of dict
        One dictionary per peak.
    """

    peak_energies = np.asarray(peak_energies, dtype=float)

    if peak_intensities is None:
        peak_intensities = np.ones_like(peak_energies)
    else:
        peak_intensities = np.asarray(peak_intensities, dtype=float)

    eigvals = np.linalg.eigvalsh(H_matrix)

    if tolerance is None:
        if T is None:
            raise ValueError(
                "Provide either tolerance or T. "
                "Recommended: tolerance = np.pi / T."
            )
        tolerance = np.pi / T

    results = []

    for peak_E, intensity in zip(peak_energies, peak_intensities):
        idx = np.argmin(np.abs(eigvals - peak_E))
        nearest_E = eigvals[idx]
        error = peak_E - nearest_E
        abs_error = abs(error)

        results.append({
            "peak_energy": peak_E,
            "peak_intensity": intensity,
            "nearest_eigenvalue_index": idx,
            "nearest_eigenvalue": nearest_E,
            "error": error,
            "abs_error": abs_error,
            "matches": abs_error <= tolerance
        })

    if sort_by == "intensity":
        results = sorted(results, key=lambda x: x["peak_intensity"], reverse=True)
    elif sort_by == "energy":
        results = sorted(results, key=lambda x: x["peak_energy"])
    elif sort_by == "error":
        results = sorted(results, key=lambda x: x["abs_error"])
    else:
        raise ValueError("sort_by must be 'intensity', 'energy', or 'error'.")

    if print_results:
        print("Peak/eigenvalue comparison")
        print(f"Tolerance: {tolerance:.6e}")

        if T is not None:
            print(f"T = {T:.6f}")
            print(f"FFT spacing 2π/T = {2 * np.pi / T:.6e}")
            print(f"Half-spacing π/T = {np.pi / T:.6e}")

        print()
        print(
            f"{'match':>7s}  "
            f"{'peak E':>18s}  "
            f"{'nearest eig E':>18s}  "
            f"{'eig idx':>7s}  "
            f"{'abs error':>12s}  "
            f"{'intensity':>12s}"
        )
        print("-" * 86)

        for r in results:
            status = "YES" if r["matches"] else "NO"
            print(
                f"{status:>7s}  "
                f"{r['peak_energy']:18.12f}  "
                f"{r['nearest_eigenvalue']:18.12f}  "
                f"{r['nearest_eigenvalue_index']:7d}  "
                f"{r['abs_error']:12.6e}  "
                f"{r['peak_intensity']:12.6e}"
            )

    return results