import numpy as np
from LinTetra import LinTetraΘ, LinTetraΘ𝔇
from QTetraInterp import QTetraInterpolation, CollectQWeights, qtetra2tetra
from numba import njit

@njit
def QuadTetraΘ(Eqtetra : np.ndarray, eF: float, iter: int):
    """
    Recursive tetrahedron rule in a single quadratic tetrahedron, weight function is W(k) = Θ(eF - E(k)).
    
    Parameters:
    Eqtetra (np.ndarray): The energy values at the vertices of the quadratic tetrahedron.
    eF (float): The energy threshold.
    iter (int): The number of iterations for recursion.
    
    Returns:
    np.ndarray: The computed weights for the quadratic tetrahedron.
    """
    FloatType = np.float64  # Use float64 for numerical stability
    if iter == 0:
        if np.max(np.abs(Eqtetra)) <= eF:   # Added the abs to compare to a real eF
            # Predefined weights when all energies are below or equal to eF
            qw = np.array([0.005208333333333333] * 4 + [0.020833333333333332] * 4 + [0.031249999999999997] * 2, dtype=FloatType)
        else:
            tmp = np.zeros(10, dtype=FloatType)  # Initialize temporary weights array
            if np.min(np.abs(Eqtetra)) < eF:
                for i in range(8):
                    res = LinTetraΘ(Eqtetra[qtetra2tetra[i, :]], eF) / 8  # Call LinTetraΘ for the current tetrahedron
                    for j in range(4):
                        tmp[qtetra2tetra[i, j]] += res[j]  # Accumulate results
            qw = tmp  # Convert to a numpy array
    else:
        eqtetras = QTetraInterpolation(Eqtetra)  # Get interpolated tetrahedrons
        qweights = np.zeros((8, 10), dtype=FloatType)  # Initialize weights for the 8 subordinate tetrahedrons
        
        for i in range(8):
            qweights[i, :] = QuadTetraΘ(eqtetras[i, :], eF, iter - 1)  # Recursive call
        
        qw = CollectQWeights(qweights)  # Collect the weights
    
    return qw

def QuadTetraΘ_zeroEF(Xqtetra, iter):
    """
    Recursive tetrahedron rule in a single quadratic tetrahedron, weight function is W(k) = Θ(X(k)).
    
    Parameters:
    Xqtetra (np.ndarray): The set of vertices for the quadratic tetrahedron.
    iter (int): The number of iterations for recursion.
    
    Returns:
    np.ndarray: The computed weights for the quadratic tetrahedron.
    """
    return QuadTetraΘ(-Xqtetra, 0, iter)  # Call with negated Xqtetra and zero as the second argument

@njit
def QuadTetraΘ𝔇(Eqtetra, eF, Dqtetra, iter):
    """
    Recursive tetrahedron rule in a single quadratic tetrahedron, weight function is W(k) = Θ(eF - E(k)) * 1/D(k).
    
    Parameters:
    Eqtetra (np.ndarray): The energy values at the vertices of the quadratic tetrahedron.
    eF (float): The energy threshold.
    Dqtetra (np.ndarray): The denominators for the weight function.
    iter (int): The number of iterations for recursion.
    
    Returns:
    np.ndarray: The computed weights for the quadratic tetrahedron.
    """
    FloatType = np.float64  # Use float64 for numerical stability
    dmax = np.max(Dqtetra)  # Maximum value in Dqtetra
    dmin = np.min(Dqtetra)  # Minimum value in Dqtetra
    
    if dmax * dmin > 0 and np.isclose(dmax, dmin, rtol=0.25):
        qw = QuadTetraΘ(Eqtetra, eF, iter) / Dqtetra  # Direct computation if dmax and dmin are close
    else:
        if iter == 0:
            tmp = np.zeros(10, dtype=FloatType)  # Initialize temporary weights array
            if np.min(Eqtetra) < eF:
                for i in range(8):
                    res = LinTetraΘ𝔇(Eqtetra[qtetra2tetra[i, :]], eF, Dqtetra[qtetra2tetra[i, :]]) / 8  # Call LinTetraΘ𝔇
                    for j in range(4):
                        tmp[qtetra2tetra[i, j]] += res[j]  # Accumulate results
            qw = tmp  # Convert to a numpy array
        else:
            eqtetras = QTetraInterpolation(Eqtetra)  # Get interpolated tetrahedrons
            dqtetras = QTetraInterpolation(Dqtetra)  # Get interpolated tetrahedrons for D
            qweights = np.zeros((8, 10), dtype=FloatType)  # Initialize weights for the 8 subordinate tetrahedrons

            for i in range(8):
                qweights[i, :] = QuadTetraΘ𝔇(eqtetras[i, :], eF, dqtetras[i, :], iter - 1)  # Recursive call
        
            qw = CollectQWeights(qweights)  # Collect the weights
    
    return qw


def QuadTetraΘ𝔇_zeroEF(Xqtetra, Dqtetra, iter):
    """
    Recursive tetrahedron rule in a single quadratic tetrahedron, weight function is W(k) = Θ(X(k)) * 1/D(k).
    
    Parameters:
    Xqtetra (np.ndarray): The set of vertices for the quadratic tetrahedron.
    Dqtetra (np.ndarray): The denominators for the weight function.
    iter (int): The number of iterations for recursion.
    
    Returns:
    np.ndarray: The computed weights for the quadratic tetrahedron.
    """
    return QuadTetraΘ𝔇(-Xqtetra, 0.0, Dqtetra, iter)  # Call with negated Xqtetra and zero as the second argument