import pennylane as qml
from pennylane import numpy as np

def VQE(symbols, geometry, electrons, charge):

    mol = qml.qchem.Molecule(symbols,geometry,charge=charge, basis_name='sto-3g', unit='bohr')

    H, qubits = qml.qchem.molecular_hamiltonian(mol)

    hf_state = qml.qchem.hf_state(electrons, qubits)

    singles, doubles = qml.qchem.excitations(electrons, qubits)

    s_wires, d_wires = qml.qchem.excitations_to_wires(singles, doubles)

    dev = qml.device("lightning.qubit", wires=qubits)

    @qml.qnode(dev)
    def circuit(params, wires, s_wires, d_wires, hf_state):
        qml.UCCSD(params, wires, s_wires, d_wires, hf_state)
        return qml.expval(H)
    
    params = np.zeros(len(singles) + len(doubles))
    optimizer = qml.GradientDescentOptimizer(stepsize=0.05)

    for n in range(501):
        params, energy = optimizer.step_and_cost(circuit, params,
        wires=range(qubits), s_wires=s_wires, d_wires=d_wires, hf_state=hf_state)
        if n % 50 == 0:
            print("step = {:},  E = {:.8f} Ha".format(n, energy))

    return H, params, qubits, d_wires, s_wires, hf_state



        





