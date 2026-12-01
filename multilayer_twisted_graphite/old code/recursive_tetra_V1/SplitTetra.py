import numpy as np
from numba import njit

@njit
def subtetra1(E, eF):
    """
    Case: e1 < eF <= e2 <= e3 <= e4
    The region inside the Fermi surface is a smaller tetrahedron.

    Parameters:
        E (list or np.array): Energies at the vertices of the tetrahedron [e1, e2, e3, e4].
        eF (float): Fermi energy.

    Returns:
        lininterp1 (np.array): Linear interpolation matrix for the smaller tetrahedron.
        vol1 (float): Volume ratio of the smaller tetrahedron to the original tetrahedron.
    """
    # Initialize the linear interpolation matrix
    lininterp1 = np.zeros((4, 4), dtype=float)
    
    # Fill the matrix based on the interpolation rules
    lininterp1[0, 0] = 1  # Vertex 1 remains unchanged
    lininterp1[1, 0] = (E[1] - eF) / (E[1] - E[0])  # Interpolation for vertex 2
    lininterp1[1, 1] = (eF - E[0]) / (E[1] - E[0])
    lininterp1[2, 0] = (E[2] - eF) / (E[2] - E[0])  # Interpolation for vertex 3
    lininterp1[2, 2] = (eF - E[0]) / (E[2] - E[0])
    lininterp1[3, 0] = (E[3] - eF) / (E[3] - E[0])  # Interpolation for vertex 4
    lininterp1[3, 3] = (eF - E[0]) / (E[3] - E[0])
    
    # Compute the volume ratio
    vol1 = (eF - E[0]) ** 3 / ((E[1] - E[0]) * (E[2] - E[0]) * (E[3] - E[0]))
    
    return lininterp1, vol1

@njit
def subtetra2(E, eF):
    """
    Case: e1 <= e2 < eF <= e3 <= e4
    The region inside the Fermi surface can be split into 3 smaller tetrahedrons.

    Parameters:
        E (list or np.array): Energies at the vertices of the tetrahedron [e1, e2, e3, e4].
        eF (float): Fermi energy.

    Returns:
        lininterp21, lininterp22, lininterp23 (np.array): Linear interpolation matrices for the 3 smaller tetrahedrons.
        vol2 (tuple): Volume ratios of the 3 smaller tetrahedrons to the original tetrahedron.
    """
    # Initialize the linear interpolation matrices
    lininterp21 = np.zeros((4, 4), dtype=float)
    lininterp22 = np.zeros((4, 4), dtype=float)
    lininterp23 = np.zeros((4, 4), dtype=float)
    
    # Fill the first interpolation matrix
    lininterp21[0, 0] = 1  # Vertex 1 remains unchanged
    lininterp21[1, 1] = (E[2] - eF) / (E[2] - E[1])  # Interpolation for vertex 2
    lininterp21[1, 2] = (eF - E[1]) / (E[2] - E[1])
    lininterp21[2, 0] = (E[2] - eF) / (E[2] - E[0])  # Interpolation for vertex 3
    lininterp21[2, 2] = (eF - E[0]) / (E[2] - E[0])
    lininterp21[3, 0] = (E[3] - eF) / (E[3] - E[0])  # Interpolation for vertex 4
    lininterp21[3, 3] = (eF - E[0]) / (E[3] - E[0])
    
    # Compute the volume ratio for the first smaller tetrahedron
    vol21 = (eF - E[0]) ** 2 / ((E[2] - E[0]) * (E[3] - E[0])) * (eF - E[2]) / (E[1] - E[2])
    
    # Fill the second interpolation matrix
    lininterp22[0, 0] = 1  # Vertex 1 remains unchanged
    lininterp22[1, 1] = (E[3] - eF) / (E[3] - E[1])  # Interpolation for vertex 2
    lininterp22[1, 3] = (eF - E[1]) / (E[3] - E[1])
    lininterp22[2, 1] = (E[2] - eF) / (E[2] - E[1])  # Interpolation for vertex 3
    lininterp22[2, 2] = (eF - E[1]) / (E[2] - E[1])
    lininterp22[3, 0] = (E[3] - eF) / (E[3] - E[0])  # Interpolation for vertex 4
    lininterp22[3, 3] = (eF - E[0]) / (E[3] - E[0])
    
    # Compute the volume ratio for the second smaller tetrahedron
    vol22 = (eF - E[1]) / (E[2] - E[1]) * (eF - E[3]) / (E[1] - E[3]) * (eF - E[0]) / (E[3] - E[0])
    
    # Fill the third interpolation matrix
    lininterp23[0, 0] = 1  # Vertex 1 remains unchanged
    lininterp23[1, 1] = 1  # Vertex 2 remains unchanged
    lininterp23[2, 1] = (E[2] - eF) / (E[2] - E[1])  # Interpolation for vertex 3
    lininterp23[2, 2] = (eF - E[1]) / (E[2] - E[1])
    lininterp23[3, 1] = (E[3] - eF) / (E[3] - E[1])  # Interpolation for vertex 4
    lininterp23[3, 3] = (eF - E[1]) / (E[3] - E[1])
    
    # Compute the volume ratio for the third smaller tetrahedron
    vol23 = (eF - E[1]) ** 2 / ((E[3] - E[1]) * (E[2] - E[1]))
    
    # Combine the volume ratios into a tuple
    vol2 = (vol21, vol22, vol23)
    
    return lininterp21, lininterp22, lininterp23, vol2

@njit
def subtetra3(E, eF):
    """
    Case: e1 <= e2 <= e3 < eF <= e4
    The region outside the Fermi surface is a smaller tetrahedron.

    Parameters:
        E (list or np.array): Energies at the vertices of the tetrahedron [e1, e2, e3, e4].
        eF (float): Fermi energy.

    Returns:
        lininterp3 (np.array): Linear interpolation matrix for the smaller tetrahedron.
        vol3 (float): Volume ratio of the smaller tetrahedron to the original tetrahedron.
    """
    # Initialize the linear interpolation matrix
    lininterp3 = np.zeros((4, 4), dtype=float)
    
    # Fill the matrix based on the interpolation rules
    lininterp3[0, 0] = (E[3] - eF) / (E[3] - E[0])  # Interpolation for vertex 1
    lininterp3[0, 3] = (eF - E[0]) / (E[3] - E[0])
    lininterp3[1, 1] = (E[3] - eF) / (E[3] - E[1])  # Interpolation for vertex 2
    lininterp3[1, 3] = (eF - E[1]) / (E[3] - E[1])
    lininterp3[2, 2] = (E[3] - eF) / (E[3] - E[2])  # Interpolation for vertex 3
    lininterp3[2, 3] = (eF - E[2]) / (E[3] - E[2])
    lininterp3[3, 3] = 1  # Vertex 4 remains unchanged
    
    # Compute the volume ratio
    vol3 = (E[3] - eF) ** 3 / ((E[3] - E[0]) * (E[3] - E[1]) * (E[3] - E[2]))
    
    return lininterp3, vol3

# Example usage
# E = [1.0, 2.0, 3.0, 4.0]  # Energies at the vertices of the tetrahedron
# eF = 2.5  # Fermi energy

# # Case 1: e1 < eF <= e2 <= e3 <= e4
# lininterp1, vol1 = subtetra1(E, eF)
# print("Case 1 - Linear Interpolation Matrix:")
# print(lininterp1)
# print("Case 1 - Volume Ratio:", vol1)

# # Case 2: e1 <= e2 < eF <= e3 <= e4
# lininterp21, lininterp22, lininterp23, vol2 = subtetra2(E, eF)
# print("\nCase 2 - Linear Interpolation Matrices:")
# print(lininterp21)
# print(lininterp22)
# print(lininterp23)
# print("Case 2 - Volume Ratios:", vol2)

# # Case 3: e1 <= e2 <= e3 < eF <= e4
# lininterp3, vol3 = subtetra3(E, eF)
# print("\nCase 3 - Linear Interpolation Matrix:")
# print(lininterp3)
# print("Case 3 - Volume Ratio:", vol3)