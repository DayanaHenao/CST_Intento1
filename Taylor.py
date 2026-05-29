import numpy as np

def exact_correlator_from_spectrum(times, eigvals, weights):
    """Exact C(t) = sum_k |c_k|^2 exp(-i E_k t)."""
    Correlator = np.zeros_like(times, dtype=complex)
    for E, w in zip(eigvals, weights):
        if w > 1e-14:
            Correlator += w * np.exp(-1j * E * times)
    return Correlator

def moment_taylor_correlator(expected_values, times, order):
  
    moments = np.zeros(order + 1, dtype=complex)
    
    moments[0] = 1.0 + 0.0j
     
    for n in range(1, order + 1):
        moments[n] = expected_values[n-1]

    Correlator = np.zeros_like(times, dtype=complex)
    term = np.ones_like(times, dtype=complex)

    Correlator += moments[0] * term 

    for n in range(1, order + 1):
       
        term = term * ((-1j * times) / n)
        Correlator += moments[n] * term
        
    return Correlator

def moment_taylor_correlator_step(expected_values, dt, times, order):

    moments = np.zeros(order + 1, dtype=complex)
    moments[0] = 1.0 + 0.0j

    for n in range(1, order + 1):
        moments[n] = expected_values[n - 1]   # ya es <H^n>

    # Coeficientes de U(dt)
    coeffs_dt = np.zeros(order + 1, dtype=complex)
    coeffs_dt[0] = 1.0 + 0.0j

    for n in range(1, order + 1):
        coeffs_dt[n] = coeffs_dt[n - 1] * (-1j * dt) / n

    Correlator = np.zeros_like(times, dtype=complex)

    for i, t in enumerate(times):

        m = int(np.rint(t / dt))

        coeffs_total = np.array([1.0 + 0.0j])

        for _ in range(m):
            coeffs_total = np.convolve(coeffs_total, coeffs_dt)
            coeffs_total = coeffs_total[:order + 1]

        Correlator[i] = np.sum(coeffs_total * moments)

    return Correlator