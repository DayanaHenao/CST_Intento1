import math
from scipy.special import jv
import numpy as np

def convert_to_chebyshev_moments(expected_values, a, b):
    
    order = len(expected_values)
    moments_h = np.array([1.0 + 0j] + list(expected_values)) 
    
    moments_hmc = np.zeros(order + 1, dtype=complex)
    for k in range(order + 1):
        for j in range(k + 1):
            binom = math.comb(k, j)
            moments_hmc[k] += binom * ((-b) ** (k - j)) * moments_h[j]
        moments_hmc[k] /= (a ** k)  
    
    T_polys = [[1.0], [0.0, 1.0]]  
    
    mu = np.zeros(order + 1, dtype=complex)
    mu[0] = moments_hmc[0]  # [T_0] = [1]
    if order >= 1:
        mu[1] = moments_hmc[1]  # [T_1] = [y]
    
    # Recurrencia T_n(y) = 2*y*T_{n-1}(y) - T_{n-2}(y)
    for n in range(2, order + 1):
        
        tn = [0.0] * (n + 1)
        for k, coeff in enumerate(T_polys[-1]):
            if k + 1 <= n:
                tn[k + 1] += 2.0 * coeff
        
        
        for k, coeff in enumerate(T_polys[-2]):
            tn[k] -= coeff
        
        
        T_polys.append(tn)
        
        
        mu[n] = 0.0 + 0.0j
        for k, coeff in enumerate(tn):
            if k <= order:
                mu[n] += coeff * moments_hmc[k]
    
    return mu


import numpy as np
from scipy.special import jv


def chebyshev_correlator_step1(mu, dt, times, a, b):
    order = len(mu) - 1

    coeffs_dt = np.zeros(order + 1, dtype=complex)

    coeffs_dt[0] = jv(0, a * dt)

    for n in range(1, order + 1):
        coeffs_dt[n] = 2.0 * ((-1j) ** n) * jv(n, a * dt)

    def chebyshev_multiply_truncated(c, d):
        result = np.zeros(order + 1, dtype=complex)

        for i, ci in enumerate(c):
            for j, dj in enumerate(d):
                if ci == 0 or dj == 0:
                    continue

                if i == 0:
                    result[j] += ci * dj

                elif j == 0:
                    result[i] += ci * dj

                else:
                    k_plus = i + j
                    k_minus = abs(i - j)

                    if k_plus <= order:
                        result[k_plus] += 0.5 * ci * dj

                    if k_minus <= order:
                        result[k_minus] += 0.5 * ci * dj

        return result

    Correlator = np.zeros_like(times, dtype=complex)

    for idx, t in enumerate(times):
        n_steps = int(np.rint(t / dt))

        coeffs_total = np.zeros(order + 1, dtype=complex)
        coeffs_total[0] = 1.0 + 0.0j

        for _ in range(n_steps):
            coeffs_total = chebyshev_multiply_truncated(
                coeffs_total,
                coeffs_dt,
            )

        Correlator[idx] = np.exp(-1j * b * t) * np.sum(
            coeffs_total * mu
        )

    return Correlator