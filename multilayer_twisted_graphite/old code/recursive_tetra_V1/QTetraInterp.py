import numpy as np
from numba import njit

# Interpolation formula for 11-th to 22-th vertex of quadratic tetrahedrons
# [ 6*v(1) + 3*v(2) - v(3) ] / 8
InterpEq1 = np.array([
    [7, 1, 4],
    [7, 4, 1],
    [9, 4, 3],
    [9, 3, 4],
    [8, 3, 2],
    [8, 2, 3],
    [5, 2, 1],
    [5, 1, 2],
    [6, 1, 3],
    [6, 3, 1],
    [10, 2, 4],
    [10, 4, 2]
])-1

# Interpolation formula for 23-th to 34-th vertex of quadratic tetrahedrons
# [ 4*v(1) + 4*v(2) + 2*v(3) - v(4) - v(5) ] / 8
InterpEq2 = np.array([
    [5, 7, 10, 2, 4],
    [5, 10, 7, 1, 4],
    [7, 10, 5, 1, 2],
    [10, 9, 8, 3, 2],
    [10, 8, 9, 4, 3],
    [9, 8, 10, 2, 4],
    [5, 8, 6, 1, 3],
    [5, 6, 8, 2, 3],
    [6, 8, 5, 1, 2],
    [6, 7, 9, 3, 4],
    [6, 9, 7, 1, 4],
    [7, 9, 6, 1, 3]
]) -1

# Interpolation formula for the 35-th vertex of quadratic tetrahedrons
# [ 2*v(1) + 2*v(2) + 2*v(3) + 2*v(4) + 2*v(5) + 2*v(6) - v(7) - v(8) - v(9) - v(10) ] / 8
InterpEq3 = np.array([5, 6, 7, 8, 9, 10, 1, 2, 3, 4]) -1

# A sub-quadratic tetrahedron is a quadratic tetrahedron split into 8 smaller quadratic tetrahedrons.
# Vertices of each quadratic tetrahedron (10 points) are given in terms of vertices of the sub-quadratic tetrahedron (35 points)
subqtetra2qtetra = np.array([
    [1, 5, 6, 7, 18, 19, 11, 30, 32, 23],
    [5, 2, 8, 10, 17, 29, 24, 16, 27, 21],
    [6, 8, 3, 9, 31, 20, 33, 15, 14, 28],
    [7, 10, 9, 4, 25, 34, 12, 26, 13, 22],
    [8, 5, 6, 7, 29, 31, 35, 30, 32, 23],
    [5, 7, 8, 10, 23, 29, 24, 35, 27, 25],
    [9, 8, 7, 6, 28, 34, 33, 35, 32, 31],
    [7, 10, 9, 8, 25, 34, 35, 26, 28, 27]
]) -1

# Vertices of a quadratic tetrahedron comprise those of a tetrahedron (4 points) and the midpoint of each edge (6 points).
# A quadratic tetrahedron can be split into 8 smaller tetrahedrons.
# Vertices of each tetrahedron (4 points) are given in terms of vertices of the quadratic tetrahedron (35 points)
qtetra2tetra = np.array([
    [1, 5, 6, 7],
    [5, 2, 8, 10],
    [6, 8, 3, 9],
    [7, 10, 9, 4],
    [8, 5, 6, 7],
    [5, 7, 8, 10],
    [9, 8, 7, 6],
    [7, 10, 9, 8]
]) -1

@njit
def QTetraInterpolation(qdata):
    """
    Given data on the vertices of a quadratic tetrahedron, compute the quadratic interpolated value at the vertex
    recognized as a sub-quadratic tetrahedron. Results are given in terms of a list of data on each of its 8 subordinate quadratic tetrahedrons.
    
    Parameters:
    qdata (array-like): An array of real or complex float values representing the data at the vertices.
    
    Returns:
    np.ndarray: A 2D array containing the interpolated values for the 8 subordinate quadratic tetrahedrons.
    """
    # Initialize an array for the sub-quadratic data
    subqdata = np.zeros(35, dtype=qdata.dtype)  # Use complex128 to accommodate complex numbers if needed
    
    # Copy the first 10 values from qdata to subqdata
    for i in range(10):
        subqdata[i] = qdata[i]
    
    # Compute values for indices 11 to 22 using InterpEq1
    for i in range(10, 22):
        subqdata[i] = (6 * qdata[InterpEq1[i - 10, 0]] + 
                    3 * qdata[InterpEq1[i - 10, 1] ] - 
                    qdata[InterpEq1[i - 10, 2]]) / 8
    
    # Compute values for indices 23 to 34 using InterpEq2
    for i in range(22, 34):
        subqdata[i] = (4 * qdata[InterpEq2[i - 22, 0]] + 
                       4 * qdata[InterpEq2[i - 22, 1]] + 
                       2 * qdata[InterpEq2[i - 22, 2]] - 
                       qdata[InterpEq2[i - 22, 3]] - 
                       qdata[InterpEq2[i - 22, 4]]) / 8
    
    # Compute the value for the 35th index using InterpEq3
    subqdata[34] = (2 * np.sum(qdata[InterpEq3[:6]]) - 
                    np.sum(qdata[InterpEq3[6:]])) / 8
    
    # Return the sub-quadratic data reshaped according to subqtetra2qtetra
    # return subqdata[subqtetra2qtetra -1]  # Adjust for 0-based indexing in Python --- fails in njit
    # Initialize an array to store the results
    result = np.empty((subqtetra2qtetra.shape[0], subqtetra2qtetra.shape[1]), dtype=subqdata.dtype)

    # Iterate over the matrix and use elements as indices
    for i in range(subqtetra2qtetra.shape[0]):
        for j in range(subqtetra2qtetra.shape[1]):
            index = subqtetra2qtetra[i, j]  # Adjust index if needed
            if 0 <= index < len(subqdata):
                result[i, j] = subqdata[index]
            else:
                result[i, j] = np.nan  # Handle out-of-bounds indices

    return result


# Create a temporary matrix for the mapping from sub-quadratic weights to quadratic weights
subqW2qWtmp = np.zeros((10, 35), dtype=float)  # Initialize a 10x35 matrix with zeros

# Set the diagonal elements to 1
for i in range(10):
    subqW2qWtmp[i, i] = 1

# Define the coefficients for the first interpolation equation
tmp1 = np.array([6, 3, -1]) / 8
for i in range(len(tmp1)):
    for j in range(11, 23):  # Indices 11 to 22
        subqW2qWtmp[InterpEq1[j - 11, i], j-1] += tmp1[i]  # Adjust for 0-based indexing

# Define the coefficients for the second interpolation equation
tmp2 = np.array([4, 4, 2, -1, -1]) / 8
for i in range(len(tmp2)):
    for j in range(23, 35):  # Indices 23 to 34
        subqW2qWtmp[InterpEq2[j - 23, i] , j-1 ] += tmp2[i]  # Adjust for 0-based indexing

# Define the coefficients for the third interpolation equation
tmp3 = np.array([2, 2, 2, 2, 2, 2, -1, -1, -1, -1]) / 8
for i in range(len(tmp3)):
    subqW2qWtmp[InterpEq3[i], 34] += tmp3[i]  # Adjust for 0-based indexing


# Finalize the matrix by dividing by 8
subqW2qW = subqW2qWtmp / 8
# for i in range(10):
#     print(subqW2qW[i,:])

@njit
def CollectQWeights(qweights):
    """
    Given weights of 8 subordinate quadratic tetrahedrons (data interpolated from master quadratic tetrahedrons),
    compute weights for master quadratic tetrahedrons.
    
    Parameters:
    qweights (np.ndarray): An array of shape (8, 10) containing the weights of the subordinate quadratic tetrahedrons.
    
    Returns:
    np.ndarray: An array containing the computed weights for the master quadratic tetrahedrons.
    """
    # Initialize an array for the sub-quadratic weights
    subqweight = np.zeros(35, dtype=qweights.dtype)  # Use the same data type as qweights
    
    # Accumulate weights for each sub-quadratic tetrahedron
    for i in range(qweights.shape[0]):  # Iterate over the first dimension (8)
        subqweight[subqtetra2qtetra[i] ] += qweights[i]  # Adjust for 0-based indexing
    
    # Compute the weights for the master quadratic tetrahedrons
    return np.dot(subqW2qW, subqweight)  # Matrix multiplication with subqW2qW

