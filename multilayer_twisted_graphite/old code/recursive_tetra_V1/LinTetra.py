import numpy as np
from SplitTetra import subtetra1,subtetra2,subtetra3
from numba import njit

@njit
def LinTetraΘ(Eraw, eF):
    """
    Linear tetrahedron rule in a single tetrahedron, weight function is W(k) = Θ(eF-E(k)).
    The closed form in Blöchl et al. PhysRevB.49.16223 (1994)
    """
    # Determine the type of float based on eF
    FloatType = type(float(eF))
    
    # Get the sorted indices of Eraw
    ind = np.argsort(Eraw)
    # E = np.array(Eraw[ind], dtype=float)  # Sort Eraw based on the indices ... fails in njit
    E = np.array([Eraw[i] for i in ind], dtype=np.float64)
    
    # Initialize weight array
    if E[0] >= eF:
        w = np.zeros(4, dtype=FloatType)
    elif E[3] < eF:
        w = np.ones(4, dtype=FloatType) / 24
    elif E[0] < eF <= E[1]:
        C = (eF - E[0])**3 / ((E[1] - E[0]) * (E[2] - E[0]) * (E[3] - E[0])) / 24
        w = np.array([
            (4 - (eF - E[0]) * (1 / (E[1] - E[0]) + 1 / (E[2] - E[0]) + 1 / (E[3] - E[0]))) * C,
            (eF - E[0]) / (E[1] - E[0]) * C,
            (eF - E[0]) / (E[2] - E[0]) * C,
            (eF - E[0]) / (E[3] - E[0]) * C
        ])
    elif E[1] < eF <= E[2]:
        C1 = (eF - E[0])**2 / ((E[3] - E[0]) * (E[2] - E[0])) / 24
        C2 = (eF - E[0]) * (eF - E[1]) * (E[2] - eF) / ((E[3] - E[0]) * (E[2] - E[1]) * (E[2] - E[0])) / 24
        C3 = (eF - E[1])**2 * (E[3] - eF) / ((E[3] - E[1]) * (E[2] - E[1]) * (E[3] - E[0])) / 24
        w = np.array([
            C1 + (C1 + C2) * (E[2] - eF) / (E[2] - E[0]) + (C1 + C2 + C3) * (E[3] - eF) / (E[3] - E[0]),
            C1 + C2 + C3 + (C2 + C3) * (E[2] - eF) / (E[2] - E[1]) + C3 * (E[3] - eF) / (E[3] - E[1]),
            (C1 + C2) * (eF - E[0]) / (E[2] - E[0]) + (C2 + C3) * (eF - E[1]) / (E[2] - E[1]),
            (C1 + C2 + C3) * (eF - E[0]) / (E[3] - E[0]) + C3 * (eF - E[1]) / (E[3] - E[1])
        ])
    elif E[2] < eF <= E[3]:
        C = (E[3] - eF)**3 / ((E[3] - E[0]) * (E[3] - E[1]) * (E[3] - E[2])) / 24
        w = FloatType(1 / 24) - C * np.array([
            (E[3] - eF) / (E[3] - E[0]),
            (E[3] - eF) / (E[3] - E[1]),
            (E[3] - eF) / (E[3] - E[2]),
            (4 - (E[3] - eF) * (1 / (E[3] - E[0]) + 1 / (E[3] - E[1]) + 1 / (E[3] - E[2])))
        ])
    
    # Return the weights in the original order
    return w[np.argsort(ind)]

def LinTetraΘ_zeroEF(Xraw):
    """
    Linear tetrahedron rule in a single tetrahedron, weight function is W(k) = Θ(X(k)).
    By splitting tetrahedron by the Fermi surface.
    """
    # Call LinTetraΘ with the negated Xraw and the zero value of the first element of Xraw
    return LinTetraΘ(-Xraw, np.zeros_like(Xraw[0]))


@njit
def RawExp(x, y, z, w):
    """
    Calculate the weighted expression based on the inputs x, y, z, and w.
    The function is singular when x approaches y, y approaches z, or y approaches w.
    """
    # Check if x is approximately equal to y, y is approximately equal to z, or y is approximately equal to w
    if np.isclose(x, y, rtol=1.0e-5) or np.isclose(y, z, rtol=1.0e-5) or np.isclose(y, w, rtol=1.0e-5):
        a = float(x)
        b = float(y)
        c = float(z)
        d = float(w)
        
        # Calculate the result using the given formula
        res = ((-a / 9 + b / 4) * a**2 - (5 * b**3) / 36 + 
                (a / 3 - b / 2) * a**2 * np.log(abs(a)) + 
                (b**3 / 6) * np.log(abs(b))) / ((a - b)**2 * (b - c) * (b - d))
    else:
        # Call the RawExp_ function for the calculation
        res = RawExp_(x, y, z, w)
    
    return res

@njit
def RawExp_(a, b, c, d):
    """
    Helper function to calculate the weighted expression without singularity checks.
    """
    # Calculate the result using the given formula
    res = ((-a / 9 + b / 4) * a**2 - (5 * b**3) / 36 + 
            (a / 3 - b / 2) * a**2 * np.log(abs(a)) + 
            (b**3 / 6) * np.log(abs(b))) / ((a - b)**2 * (b - c) * (b - d))
    
    return res

@njit
def ExpXeqY(x, y, z, w):
    """
    Limit case for RawExp when x approaches y.
    """
    # Check if y is approximately equal to z or y is approximately equal to w
    if np.isclose(y, z, rtol=1.0e-5) or np.isclose(y, w, rtol=1.0e-5):
        # Convert y, z, and w to float
        b = float(y)
        c = float(z)
        d = float(w)
        
        # Calculate the result using the specified formula
        res = (b * np.log(abs(b))) / (2 * (b - c) * (b - d))
    else:
        # Call the ExpXeqY_ function for the calculation
        res = ExpXeqY_(x, y, z, w)
    
    return res

@njit
def ExpXeqY_(a, b, c, d):
    """
    Helper function to calculate the expression without singularity checks.
    """
    # Calculate the result using the specified formula
    res = (b * np.log(abs(b))) / (2 * (b - c) * (b - d))
    
    return res

@njit
def ExpYeqZ(x, y, z, w):
    """
    Limit case for RawExp when y approaches z.
    """
    # Check if x is approximately equal to z or z is approximately equal to w
    if np.isclose(x, z, rtol=1.0e-5) or np.isclose(z, w, rtol=1.0e-5):
        a = float(x)
        # b = float(y)  # Not used in the calculation
        c = float(z)
        d = float(w)
        
        # Calculate the result using the specified formula
        res = ((a - c) * (4 * a**3 + 10 * a * c * (c - d) + c**2 * (6 * c - d) - a**2 * (8 * c + d)) - 
                6 * a**2 * (2 * a**2 - 6 * a * c + 6 * c**2 + a * d - 3 * c * d) * np.log(abs(a)) + 
                6 * c**2 * (2 * a * c - 3 * a * d + c * d) * np.log(abs(c))) / (36 * (a - c)**3 * (c - d)**2)
    else:
        # Call the ExpYeqZ_ function for the calculation
        res = ExpYeqZ_(x, y, z, w)
    
    return res

@njit
def ExpYeqZ_(a, b, c, d):
    """
    Helper function to calculate the expression without singularity checks.
    """
    # Calculate the result using the specified formula
    res = ((a - c) * (4 * a**3 + 10 * a * c * (c - d) + c**2 * (6 * c - d) - a**2 * (8 * c + d)) - 
           6 * a**2 * (2 * a**2 - 6 * a * c + 6 * c**2 + a * d - 3 * c * d) * np.log(abs(a)) + 
           6 * c**2 * (2 * a * c - 3 * a * d + c * d) * np.log(abs(c))) / (36 * (a - c)**3 * (c - d)**2)
    
    return res

@njit
def ExpYZeqW(x, y, z, w):
    """
    Limit case for RawExp when y and z approach w.
    """
    # Check if x is approximately equal to w
    if np.isclose(x, w, rtol=1.0e-5):
        a = float(x)
        # b = float(y)  # Not used in the calculation
        # c = float(z)  # Not used in the calculation
        d = float(w)
        
        # Calculate the result using the specified formula
        res = (2 * a**3 + 3 * a**2 * d - 6 * a * d**2 + d**3 - 
               6 * a**2 * d * np.log(abs(a)) + 6 * a**2 * d * np.log(abs(d))) / (12 * (a - d)**4)
    else:
        # Call the ExpYZeqW_ function for the calculation
        res = ExpYZeqW_(x, y, z, w)
    
    return res

@njit
def ExpYZeqW_(a, b, c, d):
    """
    Helper function to calculate the expression without singularity checks.
    """
    # Calculate the result using the specified formula
    res = (2 * a**3 + 3 * a**2 * d - 6 * a * d**2 + d**3 - 
           6 * a**2 * d * np.log(abs(a)) + 6 * a**2 * d * np.log(abs(d))) / (12 * (a - d)**4)
    
    return res

@njit
def ExpXYeqZ(x, y, z, w):
    """
    Limit case for RawExp when x and y approach z.
    """
    # Check if z is approximately equal to w
    if np.isclose(z, w, rtol=1.0e-5):
        # c = float(z)  # Not used in the calculation
        d = float(w)
        
        # Calculate the result using the specified formula
        res = -((-z + d + (2 * z + d) * np.log(abs(z))) / (6 * (z - d)**2))
    else:
        # Call the ExpXYeqZ_ function for the calculation
        res = ExpXYeqZ_(x, y, z, w)
    
    return res

@njit
def ExpXYeqZ_(a, b, c, d):
    """
    Helper function to calculate the expression without singularity checks.
    """
    # Calculate the result using the specified formula
    res = -((-c + d + (2 * c + d) * np.log(abs(c))) / (6 * (c - d)**2))
    
    return res

@njit
def FracTetraWeight(x, y, z, w):
    """
    Calculate the weight for x based on the given values y, z, and w.
    The weight is computed using various limit cases based on the proximity of the values.
    """
    # Create an array of y, z, w and sort it
    yzw = np.array([y, z, w])
    ind = np.argsort(yzw)  # Get the sorted indices
    v = np.array([x, yzw[ind[0]], yzw[ind[1]], yzw[ind[2]]])  # Create the sorted array v

    # Check for various cases based on the proximity of the values
    if np.isclose(v[0], v[1], rtol=1.0e-8):
        if np.isclose(v[1], v[2], rtol=1.0e-8):
            if np.isclose(v[2], v[3], rtol=1.0e-8):  # 1==2==3==4
                res = 1 / v[0] / 24
            else:  # 1==2==3/=4
                res = ExpXYeqZ(v[0], v[1], v[2], v[3]) + RawExp(v[0], v[3], v[1], v[2])
        else:
            if np.isclose(v[2], v[3], rtol=1.0e-8):  # 1==2/=3==4
                res = ExpXeqY(v[0], v[1], v[2], v[3]) + ExpYeqZ(v[0], v[2], v[3], v[1])
            else:  # 1==2/=3/=4
                res = (ExpXeqY(v[0], v[1], v[2], v[3]) + 
                        RawExp(v[0], v[2], v[3], v[1]) + 
                        RawExp(v[0], v[3], v[1], v[2]))
    elif np.isclose(v[0], v[2], rtol=1.0e-8):
        if np.isclose(v[2], v[3], rtol=1.0e-8):  # 1==3==4/=2
            res = ExpXYeqZ(v[0], v[2], v[3], v[1]) + RawExp(v[0], v[1], v[2], v[3])
        else:  # 1==3/=4/=2
            res = (ExpXeqY(v[0], v[2], v[3], v[1]) + 
                    RawExp(v[0], v[1], v[2], v[3]) + 
                    RawExp(v[0], v[3], v[1], v[2]))
    elif np.isclose(v[0], v[3], rtol=1.0e-8):
        if np.isclose(v[1], v[2], rtol=1.0e-8):  # 1==4/=2==3
            res = ExpXeqY(v[0], v[3], v[1], v[2]) + ExpYeqZ(v[0], v[1], v[2], v[3])
        else:  # 1==4/=2/=3
            res = (ExpXeqY(v[0], v[3], v[1], v[2]) + 
                    RawExp(v[0], v[1], v[2], v[3]) + 
                    RawExp(v[0], v[2], v[3], v[1]))
    elif np.isclose(v[1], v[2], rtol=1.0e-8):
        if np.isclose(v[2], v[3], rtol=1.0e-8):  # 1/=2==3==4
            res = ExpYZeqW(v[0], v[1], v[2], v[3])
        else:  # 1/=2==3/=4
            res = ExpYeqZ(v[0], v[1], v[2], v[3]) + RawExp(v[0], v[3], v[1], v[2])
    elif np.isclose(v[2], v[3], rtol=1.0e-8):  # 1/=2/=3==4
        res = ExpYeqZ(v[0], v[2], v[3], v[1]) + RawExp(v[0], v[1], v[2], v[3])
    else:  # 1/=2/=3/=4
        res = (RawExp(v[0], v[1], v[2], v[3]) + 
                RawExp(v[0], v[2], v[3], v[1]) + 
                RawExp(v[0], v[3], v[1], v[2]))

    return float(res)  # Return the result as a float

@njit
def LinTetra𝔇(D):
    """
    Linear tetrahedron rule in a single tetrahedron, weight function is W(k) = 1/𝔇(k).
    """
    # Calculate the weights for each vertex of the tetrahedron using FracTetraWeight

    weights = np.array([
        FracTetraWeight(D[0], D[1], D[2], D[3]),
        FracTetraWeight(D[1], D[2], D[3], D[0]),
        FracTetraWeight(D[2], D[3], D[0], D[1]),
        FracTetraWeight(D[3], D[0], D[1], D[2])
    ])
    
    return weights  # Return the weights as a numpy array

@njit
def LinTetraΘ𝔇(Eraw, eF, Dnom):
    """
    Linear tetrahedron rule in a single tetrahedron, weight function is W(k) = Θ(eF - E(k)) ⋅ 1/D(k).
    """
    # Determine the type of float based on eF
    FloatType = type(float(eF))
    
    # Get the sorted indices of Eraw
    ind = np.argsort(Eraw)  # fix for njit ??? check julia code
    # E = np.array(Eraw[ind], dtype=float)  # Sort Eraw based on the indices  ... fails in njit
    E = np.array([Eraw[i] for i in ind], dtype=np.float64)
    # D = np.array(Dnom[ind], dtype=float)  # Sort Dnom based on the same indices ... fails in njit
    D = np.array([Dnom[i] for i in ind], dtype=np.float64)


    # Initialize weight array
    if E[0] >= eF:
        w = np.zeros(4, dtype=FloatType)
    elif E[3] < eF:
        w = LinTetra𝔇(D)  # Call LinTetra𝔇 with D
    elif E[0] < eF <= E[1]:
        l1, vol1 = subtetra1(E, eF)  # Get the first sub-tetrahedron and its volume
        w = vol1 * np.transpose(l1) @ LinTetra𝔇(l1 @ D)  # Matrix multiplication
    elif E[1] < eF <= E[2]:
        l21, l22, l23, vol2 = subtetra2(E, eF)  # Get the second sub-tetrahedrons and their volumes
        w = (vol2[0] * np.transpose(l21) @ LinTetra𝔇(l21 @ D) +
             vol2[1] * np.transpose(l22) @ LinTetra𝔇(l22 @ D) +
             vol2[2] * np.transpose(l23) @ LinTetra𝔇(l23 @ D))
    elif E[2] < eF <= E[3]:
        l3, vol3 = subtetra3(E, eF)  # Get the third sub-tetrahedron and its volume
        w = LinTetra𝔇(D) - vol3 * np.transpose(l3) @ LinTetra𝔇(l3 @  D)
    
    # Initialize result array
    res = np.zeros(4, dtype=FloatType)
    res[ind] = w  # Assign weights to the original indices

    if np.any(np.isnan(res)):
        print("------------------------------presence of nans coming from LinTetraΘ𝔇")
        print("eF: ", eF)
        print("E: ", E)
        print("D: ", D)
        print("l1: ", l1)
        print("vol1: ", vol1)
        print("LinTetra𝔇(l1 @ D)", LinTetra𝔇(l1 @ D))
        print("w: ", w)
        

    return res  # Return the result array


def LinTetraΘ𝔇_X(Xraw, Dnom):
    """
    Linear tetrahedron rule in a single tetrahedron, weight function is W(k) = Θ(X(k)) ⋅ 1/D(k).
    """
    # Call LinTetraΘD with the negated Xraw and a zero value of the same type as the first element of Xraw
    return _LinTetraΘ𝔇(-Xraw, np.zeros_like(Xraw[0]), Dnom)

                        