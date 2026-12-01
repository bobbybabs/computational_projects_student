import numpy as np
from numba import njit

box2tetra = np.array([[1, 2, 3, 6], [4, 2, 3, 6], [1, 5, 3, 6], 
                     [7, 5, 3, 6], [4, 8, 3, 6], [7, 8, 3, 6]]) -1

btetrahead = np.array([[1, 1, 1], [3, 3, 1], 
              [1, 1, 1], [1, 3, 3], 
              [3, 3, 1], [1, 3, 3]])

qtetravertex = np.array([[0, 0, 0], [2, 0, 0], [0, 2, 0], [0, 0, 2], 
                            [1, 0, 0], [0, 1, 0], [0, 0, 1], [1, 1, 0], 
                            [0, 1, 1], [1, 0, 1]])


def shapeToRanges(input_tuple):
    """
    Create a list of ranges from a tuple of integers.

    :param input_tuple: A tuple of integers where each integer represents the end of a range.
    :return: A list of range objects.
    """
    ranges_list = []

    for dim in input_tuple:
        # Create a range for the current dimension and append it to the list
        ranges_list.append(range(dim))

    return ranges_list



def cartesian_indices_3D(input_data):
    """
    Generate Cartesian indices for given  3D ranges or  3D shape

    Parameters:
    input_data (tuple of ranges or shape): A tuple of range objects specifying the ranges for each dimension.

    Returns:
    list of tuples: A list of Cartesian indices.
    """

    # Not supported by njit, si changed the signature
    if all(isinstance(dim, int) for dim in input_data):
            # Input is a shape tuple
        ranges = tuple(range(dim) for dim in input_data) # this line also not supported by njit
    elif all(isinstance(dim, range) for dim in input_data):
        # Input is a tuple of range objects
        ranges = input_data

    else:
        raise ValueError("Input must be a tuple of integers (shape) or a tuple of range objects.")


    tuple_list=[]

    for v1 in ranges[2]:
        for v2 in ranges[1]:
            for v3 in ranges[0]:
                tuple_list.append((v3, v2, v1))

    return tuple_list


def select_tuples(tuples_list, values_list):
    """
    Select tuples based on a list of values for each element.

    :param tuples_list: List of tuples to filter.
    :param values_list: List of lists, where each sublist contains the values to match for each corresponding element in the tuples.
    :return: List of selected tuples that match the criteria.
    """
    selected_tuples = [
        t for t in tuples_list
        if all(t[i] in values_list[i] for i in range(len(values_list)))
    ]
    return selected_tuples

def filter_tuples(tuples_list, filter_tuple_list):
    """
    Filter a list of tuples based on a given filter tuple (a, b, c).

    Parameters:
    tuples_list (list of tuples): The list of tuples to filter.
    filter_tuple (tuple): A tuple (a, b, c) used for filtering.

    Returns:
    tuple: The resulting tuple (x, y, z) based on the filter criteria.
    """
    tuple_list = []
    for tuple_item in filter_tuple_list:
        a, b, c = tuple_item

        # Step 1: Extract the a-th tuple
        if a < 1 or a > len(tuples_list):
            raise IndexError("Index a is out of bounds.")
        x_tuple = tuples_list[a - 1]  # Adjust for zero-based indexing
        x = x_tuple[0]

        # Step 2: Count occurrences of x and extract the b-th occurrence
        x_occurrences = [t for t in tuples_list if t[0] == x]
        if b < 1 or b > len(x_occurrences):
            raise IndexError("Index b is out of bounds for occurrences of x.")
        y_tuple = x_occurrences[b - 1]
        y = y_tuple[1]

        # Step 3: Count occurrences of (x, y) and extract the c-th occurrence
        xy_occurrences = [t for t in tuples_list if t[0] == x and t[1] == y]
        if c < 1 or c > len(xy_occurrences):
            raise IndexError("Index c is out of bounds for occurrences of (x, y).")
        result_tuple = xy_occurrences[c - 1]

        tuple_list.append(result_tuple)

    return tuple_list

# @njit
# def reduceTuple(t):
#     return tuple(x - 1 for x in t)

# @njit
# def maxTupleElement(t):
#     max_value = float('-inf')
#     for tuple_group in t:
#         # Iterate through each tuple in the tuple group
#         for inner_tuple in tuple_group:
#             # Iterate through each element in the inner tuple
#             for element in inner_tuple:
#                 # Update the maximum value if the current element is greater
#                 if element > max_value:
#                     max_value = element
#     return max_value


def Mesh2QTetra(Nxplus1, Nyplus1, Nzplus1):
    Index = cartesian_indices_3D((Nxplus1, Nyplus1, Nzplus1))
    I2 = (2,) * len(Index[0])

    box1 = cartesian_indices_3D((2,2,2))

    tetra1 = np.array(box1)[box2tetra]

    edges = tetra1[:, 1:4] - tetra1[:, 0:1]

    edgesT = edges.transpose(0, 2, 1)
    C = np.matmul(edgesT, qtetravertex.T)
    resultEdges = C.transpose(0, 2, 1)

    bbox2qtetra = resultEdges + btetrahead[:, np.newaxis, :] # Broadcasting btetrahead to match result's shape

    maxIndex = max(max(t) for t in Index) #fails with njit
    # maxIndex = maxTupleElement(Index)

    idx_range  = range(1,maxIndex+1,2)
    selected_indexes = np.array(select_tuples(Index, (idx_range,idx_range,idx_range)))

    BBoxs = []
    for i in  selected_indexes:
        t = (range (i[0],i[0]+I2[0]+1),range (i[1],i[1]+I2[1]+1),range (i[2],i[2]+I2[2]+1))
        ci = cartesian_indices_3D(t)
        BBoxs.append(ci)


    QTetras = []
    for bbox in BBoxs:
        for b in bbox2qtetra:
            xt = filter_tuples(bbox, b)
            new_t = [tuple(x - 1 for x in t) for t in xt ] # shift to 0 indexing (1 in Julia) ---- fails with njit
            #new_t =  [reduceTuple(t) for t in xt ]
            QTetras.append(new_t)

    return QTetras


def cartesianIndexArray3D(index_list, indexed_matrix):
    """
    Indexed values  from a matrix based on a mxn list of tuples(3D) .
 
    Parameters:
    index_list (list of tuples): The list of tuples (3D) to index into the 3D indexed_matrix.
    indexed_matrix: A 3D matrix to serve as the source of data 

    Returns:
    matrix: The resulting 2D matrix of size of the index_list.
    """
    nCols = len(index_list[0])
    result_matrix = np.zeros((len(index_list), nCols))

    # Fill the result matrix using the indices
    for row, qt in enumerate(index_list):
        for col, (i, j, k) in enumerate(qt):
            result_matrix[row, col] = indexed_matrix[i, j, k]

    return result_matrix


def cartesianIndexArray3D_add(index_list, indexed_matrix, source_matrix):
    """
    Indexed values  from a matrix based on a mxn list of tuples(3D)  are augmented by adding 
    corresponding source_matrix values.
 
    Parameters:
    index_list (list of tuples): The list of tuples (3D) to index into the 3D indexed_matrix.
    indexed_matrix: A 3D matrix to serve as the target data 
    source_matrix: the 2D data to be added to indexed_matrix

    Returns:
    matrix: The resulting matrix of size of the index list.
    """

    # Fill the result matrix using the indices
    for row, qt in enumerate(index_list):
        for col, (i, j, k) in enumerate(qt):
            indexed_matrix[i , j, k] += source_matrix[row, col]