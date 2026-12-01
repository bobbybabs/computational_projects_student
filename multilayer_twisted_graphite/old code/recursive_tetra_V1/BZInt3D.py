import numpy as np
# from numba import njit, jit, prange  # For parallelization and optimization
# from typing import List, Tuple
from numba import njit, prange
from SplitMesh import Mesh2QTetra, cartesianIndexArray3D, cartesianIndexArray3D_add
from QuadTetra import QuadTetraΘ𝔇


# Assuming the existence of equivalent Python functions for the included Julia files
# from SplitMesh import Mesh2QTetra



@njit(parallel = True, fastmath = True)
def doQuad (numRuns, WQTetras,EQTetras,DQTetras,eF,iter):
    for i in prange(numRuns):
        WQTetras[i, :] = QuadTetraΘ𝔇(EQTetras[i, :], eF, DQTetras[i, :], iter) # this function is recursive

def Quad3DRuleΘ𝔇(Emesh: np.ndarray, eF: float, Dmesh: np.ndarray, iter: int = 2) -> np.ndarray:
    """
    Recursive tetrahedron method for weight function W(k) = 1/D(k) Θ(eF - E(k)).

    Parameters:
    - Emesh: A 3D numpy array representing the energy mesh.
    - eF: Fermi energy level.
    - Dmesh: A 3D numpy array representing the D(k) values.
    - iter: Number of iterations for recursion (default is 2).

    Returns:
    - Wmesh: A 3D numpy array representing the weight function.
    """

    QTetras = Mesh2QTetra(*Emesh.shape)  # Convert mesh to quadrature tetrahedrons

    EQTetras = cartesianIndexArray3D(QTetras,Emesh)  # Extract energy values (2D) for each quadrature tetrahedron
    DQTetras = cartesianIndexArray3D(QTetras,Dmesh)  # Extract D(k) values (2D)  for each quadrature tetrahedron
    WQTetras = np.zeros_like(EQTetras)  # Initialize weight array (2D) for quadrature tetrahedrons

    # Parallel computation over quadrature tetrahedrons

    numRuns = len(QTetras)
    # for i in range(numRuns):
    #     WQTetras[i, :] = QuadTetraΘ𝔇(EQTetras[i, :], eF, DQTetras[i, :], iter) # this function is recursive

    doQuad (numRuns, WQTetras,EQTetras,DQTetras,eF,iter)

    Wmesh = np.zeros_like(Emesh, dtype=float)  # Initialize output weight 3D mesh
    cartesianIndexArray3D_add(QTetras, Wmesh, WQTetras)

   # return Wmesh / QTetras.shape[0] * 6  # Normalize and return
    return Wmesh / len(QTetras) * 6  # Normalize and return


