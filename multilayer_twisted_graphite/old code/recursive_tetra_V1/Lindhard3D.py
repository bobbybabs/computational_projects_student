import numpy as np
from BZInt3D import Quad3DRuleΘ𝔇 #, Quad3DRuleΘδ
import time
from datetime import datetime
# from scipy.integrate import quad
# from scipy.special import erf

# Define a newaxis for broadcasting purposes
newaxis = np.newaxis

def KmeshGen3D(kxrange, kyrange, kzrange, SIZE):
    """
    Generate a 3D mesh grid for kx, ky, kz.
    
    Parameters:
    - kxrange: tuple (start, end) for kx range
    - kyrange: tuple (start, end) for ky range
    - kzrange: tuple (start, end) for kz range
    - SIZE: tuple (Nx, Ny, Nz) for the number of points in each direction
    
    Returns:
    - kx, ky, kz: 3D mesh grids
    """
    kx = np.linspace(kxrange[0], kxrange[1], SIZE[0])
    ky = np.linspace(kyrange[0], kyrange[1], SIZE[1])
    kz = np.linspace(kzrange[0], kzrange[1], SIZE[2])
    return kx[:, newaxis, newaxis], ky[newaxis, :, newaxis], kz[newaxis, newaxis, :]

def heaviside(t):
    """
    Heaviside step function.
    
    Parameters:
    - t: input value
    
    Returns:
    - 0.5 * (sign(t) + 1)
    """
    return 0.5 * (np.sign(t) + 1)

def ReLindhard3D(q, v):
    """
    Real part of the Lindhard function in 3D.
    
    Parameters:
    - q: momentum transfer
    - v: frequency
    
    Returns:
    - Real part of the Lindhard function
    """
    if q == 0.0 and v == 0.0:
        return -1.0
    else:
        vp = v / q + q / 2
        vm = v / q - q / 2
        return -(1/2 - (1 - vm**2) / (4 * q) * np.log(np.abs((vm + 1) / (vm - 1))) +
                (1 - vp**2) / (4 * q) * np.log(np.abs((vp + 1) / (vp - 1))))


def NLinhard3D_Re(qx, v=0.0):
    """
    Numerical calculation of the real part of the Lindhard function in 3D.
    
    Parameters:
    - qx: momentum transfer (qx >= 0)
    - v: frequency
    
    Returns:
    - Real part of the Lindhard function
    """
    q = np.abs(qx)
    Nx = int(np.ceil(8 + 4 * np.abs(q)))
    Nx = Nx if Nx % 2 != 0 else Nx + 1

    KX, KY, KZ = KmeshGen3D([-1.125 - q, 1.120], [-1.125, 1.120], [-1.125, 1.120], (Nx,9,9))
    vol = (1.120 + 1.125 + q) * (1.120 + 1.125) * (1.120 + 1.125)
    Ek = (KX**2 + KY**2 + KZ**2) / 2.0
    Ekplusq = ((KX + q)**2 + KY**2 + KZ**2) / 2.0
    Dk = (v + Ek - Ekplusq) * (4 * np.pi)
    eF = 0.5
    Wmesh = Quad3DRuleΘ𝔇(Ek, eF, Dk) - Quad3DRuleΘ𝔇(Ekplusq, eF, Dk)
    return np.sum(Wmesh) * vol



# Zero frequency testing
start = time.time()
print("Start time For  Zero frequency Linhard3D = %s" % datetime.now().time())
qlist = np.linspace(0.02, 4, 40)
res = np.array([NLinhard3D_Re(q, 0.0) for q in qlist])
anal = np.array([ReLindhard3D(q, 0.0) for q in qlist])
end = time.time()
print("Elapsed time For  Zero frequency Linhard3D = %s" % (end - start))

np.savez('lindhard3D_arrays.npz', qlist=qlist, res = res, anal=anal)



# plt.figure()
# plt.scatter(qlist, -res, marker='x', s=20, c='red', label="numerical")
# plt.plot(qlist, -anal, label="accurate", color='black')
# plt.title(r"$\chi_0(q,\omega=0)$")
# plt.xlabel("q/kF")
# plt.ylabel(r"$-\chi_0/N(0)$")
# plt.legend()
# plt.show()

# plt.figure()
# plt.scatter(qlist, np.abs((anal - res) / anal), marker='x', s=20, c='red')
# plt.title("relative error")
# plt.xlabel("q/kF")
# plt.ylabel("err")
# plt.yscale('log')
# plt.show()

# Finite frequency testing
# q = 0.5
# wlist = np.linspace(0, 1, 40)
# res_Re = np.array([NLinhard3D_Re(q, w) for w in wlist])
# res_Im = np.array([NLinhard3D_Im(q, w) for w in wlist])
# anal_Re = np.array([ReLindhard3D(q, w) for w in wlist])
# anal_Im = np.array([ImLindhard3D(q, w) for w in wlist])

# plt.figure()
# plt.scatter(qlist, -res_Re, marker='x', s=20, c='red', label="numerical")
# plt.plot(qlist, -anal_Re, label="accurate", color='black')
# plt.title(r"Re$\chi_0(q=0.5k_F,\omega)$")
# plt.xlabel("q/kF")
# plt.ylabel(r"$-\chi_0/N(0)$")
# plt.legend()
# plt.show()

# plt.figure()
# plt.scatter(qlist, np.abs((anal_Re - res_Re) / anal_Re), marker='x', s=20, c='red')
# plt.title("relative error")
# plt.xlabel("q/kF")
# plt.ylabel("err")
# plt.yscale('log')
# plt.show()

# plt.figure()
# plt.scatter(qlist, -res_Im, marker='x', s=20, c='red', label="numerical")
# plt.plot(qlist, -anal_Im, label="accurate", color='black')
# plt.title(r"Im$\chi_0(q=0.5k_F,\omega)$")
# plt.xlabel("q/kF")
# plt.ylabel(r"$-\chi_0/N(0)$")
# plt.legend()
# plt.show()

# plt.figure()
# plt.scatter(qlist, np.abs((anal_Im - res_Im) / anal_Im), marker='x', s=20, c='red')
# plt.title("relative error")
# plt.xlabel("q/kF")
# plt.ylabel("err")
# plt.yscale('log')
# plt.show()