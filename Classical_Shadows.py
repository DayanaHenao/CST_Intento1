import pennylane as qml
import numpy as np
from tqdm import tqdm

def calculate_classical_shadow(circuit_template, params, shadow_size, num_qubits, d_wires, s_wires, hf_state):
    unitary_ensemble = [qml.PauliX, qml.PauliY, qml.PauliZ]

    unitary_ids = np.random.randint(0, 3, size=(shadow_size, num_qubits))
    outcomes = np.zeros((shadow_size, num_qubits))

    for ns in tqdm(range(shadow_size), desc="Progreso del Shadow"):
        obs = [unitary_ensemble[int(unitary_ids[ns, i])](i) for i in range(num_qubits)]

        outcomes[ns, :] = np.array(circuit_template(params, obs=obs, wires=range(num_qubits),s_wires=s_wires,
                                  d_wires=d_wires,hf_state=hf_state)).flatten()

    return outcomes, unitary_ids


def convert_pennylane_op(op, num_qubits):

    mapping = {
        "PauliX": 0,
        "PauliY": 1,
        "PauliZ": 2
    }

    pauli = [-1] * num_qubits
    
    if hasattr(op, "operands") and len(op.operands) > 0:
        for factor in op.operands:
            pauli[factor.wires[0]] = mapping[factor.name]
        return pauli

    
    if op.name == "Identity":
        return pauli

    
    pauli[op.wires[0]] = mapping[op.name]
    return pauli



def estimate_pauli_string_preskill(outcomes, unitary_ids, pauli_op):

    N = outcomes.shape[0]
    num_qubits = outcomes.shape[1]

    pauli_string = convert_pennylane_op(pauli_op, num_qubits)
    
    hits = 0
    sum_contributions = 0

    for i in range(N):
        contrib = 1
        valid = True

        for q in range(num_qubits):
            target = pauli_string[q]
            measures = unitary_ids[i, q]
           
            if target == -1:
                continue

            if target != measures:
                valid = False
                break
              
            contrib *= outcomes[i, q]

        if valid:
            hits += 1
            sum_contributions += contrib

   
    if hits == 0:
        return 0.0

    
    return sum_contributions / hits


def expected_values_from_shadow(order, H, outcomes, unitary_ids):
    
    Hamiltonians = []
    powers = []
    expected_values = []

    current_H = H

    for p in range(1, order + 1):
        powers.append(p)
        Hamiltonians.append(current_H)
        current_H = current_H @ H
    
    for i in range(len(Hamiltonians)):
        H_coeffs, H_ops = Hamiltonians[i].terms()
        expected_value = 0.0 +0.0j
        for c, op in zip(H_coeffs, H_ops):
            expected_value += c * estimate_pauli_string_preskill(outcomes, unitary_ids, op)
        expected_values.append(expected_value)

    return expected_values