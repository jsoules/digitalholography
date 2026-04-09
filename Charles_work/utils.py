import numpy as np
import torch
import torch.fft as fft
import torch.nn.functional as F

def TFTmod(v, w, its, seed):
    if np.abs(np.linalg.norm(v) - np.linalg.norm(w)) > 1e-13:
        print('Vectors must have the same norm')
        return None, None, None, None

    N = len(v)
    z0 = v
    np.random.seed(seed)
    rth = np.random.rand(N, 1)
    z0 = z0 * np.exp(1j * rth)

    err = np.zeros(its)
    cerr = np.zeros(its)

    for j in range(its):
        z00 = z0.copy()
        fz0 = np.fft.fft(z0) / np.sqrt(N)
        fz1 = PA(fz0, w)
        z1 = np.fft.ifft(np.sqrt(N) * fz1)
        z0 = PA(z1, v)
        cerr[j] = np.linalg.norm(z00 - z0)
        fz0 = np.fft.fft(z0) / np.sqrt(N)
        psi = -np.angle(np.dot(np.conj(fz0), fz1))
        z0 = np.exp(1j * psi) * z0
        err[j] = np.linalg.norm(z0 - z1) / np.linalg.norm(z0)

    z = z0
    fz = fz1

    return z, fz, err, cerr


def TFTmod_torch(v, w, its, seed):
    if torch.abs(torch.norm(v) - torch.norm(w)) > 1e-13:
        print('Vectors must have the same norm')
        return None, None, None, None

    N = len(v)
    device = v.device

    z0 = v.clone()
    torch.manual_seed(seed)
    rth = torch.rand(N, 1, device=device)
    z0 = z0 * torch.exp(1j * rth)

    err = torch.zeros(its, device=device)
    cerr = torch.zeros(its, device=device)

    for j in range(its):
        z00 = z0.clone()
        fz0 = torch.fft.fft(z0) #/ torch.sqrt(torch.tensor(N, dtype=torch.float, device=device))
        fz1 = PA_torch(fz0, w)
        z1 = torch.fft.ifft(torch.sqrt(torch.tensor(N, dtype=torch.float, device=device)) * fz1)
        z0 = PA_torch(z1, v)
        cerr[j] = torch.norm(z00 - z0)
        fz0 = torch.fft.fft(z0) #/ torch.sqrt(torch.tensor(N, dtype=torch.float, device=device))
        psi = -torch.angle(torch.matmul(torch.conj(fz0).T, fz1))
        z0 = torch.exp(1j * psi) * z0
        err[j] = torch.norm(z0 - z1) / torch.norm(z0)

    z = z0
    fz = fz1

    return z, fz, err, cerr


def PA_torch(z0, v):
    z1 = (z0 / torch.abs(z0)) * v
    #z1[torch.isnan(z1)] = 0
    return z1


def PA(z0, v):
    # The projection onto the torus D(theta)v
    z1 = (z0 / np.abs(z0)) * v
    z1[np.isnan(z1)] = 0
    return z1

def cdist(x, y):
    # Compute the distance between two vectors mod the diagonal action of C^*.
    # Make sure the vectors have the same length
    x = x / np.linalg.norm(x)
    y = y / np.linalg.norm(y)
    # Find the rotation that minimizes the distance
    ang = -np.angle(np.dot(x.conj().T, y))
    d = np.linalg.norm(x - np.exp(1j * ang) * y)
    return d

def HyMap(z0, v, w, b):
    # This is the hybrid map defined by 2 tori: abs(z) = v and abs(z) = w
    # Take the unitary Fourier transform
    N = len(z0)
    fz0 = np.fft.fft(z0) / np.sqrt(N)
    # Project onto the torus defined by w
    fz1 = PA(fz0, w)
    # This is F(R_B(z0))
    frz1 = (1 + b) * fz1 - fz0
    # Take the unitary inverse Fourier transforms
    rz1 = np.fft.ifft(np.sqrt(N) * frz1)
    z1 = np.fft.ifft(np.sqrt(N) * fz1)
    # Project onto the torus defined by v
    z2 = PA(rz1, v)
    # The hybrid map
    zout = z0 + z2 - b * z1
    # Project z0 onto the torus defined by v
    u0 = np.fft.fft(z0 / np.sqrt(N))
    u0 = PA(u0, w)
    uout = np.fft.ifft(u0 * np.sqrt(N))
    fzout = fz1
    return zout, fzout, uout

def TFThybrid(v, w, its, seed, b=None):
    # We input two positive vectors v and w and the number of iterates.
    if np.abs(np.linalg.norm(v) - np.linalg.norm(w)) > 1e-13:
        print('Vectors must have the same norm')
        return None, None, None, None, None
    N = len(v)
    z0 = v
    # Use the relaxation parameter if it's given, otherwise set to 1
    if b is None:
        b = 1
    # Initialize the random number generator
    np.random.seed(seed)
    rth = np.random.rand(N, 1)
    # Initial random phases for z0
    z0 = z0 * np.exp(2 * np.pi * 1j * rth)
    # Here we iterate the hybrid map
    cerr = np.zeros(its)
    for j in range(its):
        # Record the previous iterate
        z00 = z0
        z0, fz1, u0 = HyMap(z0, v, w, b)
        # Check convergence of z0
        cerr[j] = np.linalg.norm(z00 - z0)
    # Record the final relative residuals
    resid = np.zeros(2)
    resid[0] = np.linalg.norm(np.abs(u0) - v) / np.linalg.norm(v)
    resid[1] = np.linalg.norm(np.abs(np.fft.fft(u0 / np.sqrt(N))) - w) / np.linalg.norm(w)
    return z0, fz1, u0, resid, cerr


def TFThybrid_torch(v, w, its, seed, b=None):
    if torch.abs(torch.norm(v) - torch.norm(w)) > 1e-13:
        print('Vectors must have the same norm')
        exit()
    
    N = len(v)
    z0 = v.clone()
    
    if b is None:
        b = torch.tensor(1.)
    
    torch.manual_seed(seed)
    rth = torch.rand(N).to(v.device)
    z0 = z0 * torch.exp(2 * torch.pi * 1j * rth)
    
    for j in range(its):
        z00 = z0.clone()
        z0, fz1, u0 = HyMap_torch(z0, v, w, b)
        cerr = torch.norm(z00 - z0)
    
    resid = [torch.norm(torch.abs(u0) - v) / torch.norm(v),
             torch.norm(torch.abs(fft.ifft(u0 / np.sqrt(N))) - w) / torch.norm(w)]
    
    return z0, fz1, u0, resid, cerr

def cdist(x, y):
    x = x / torch.norm(x)
    y = y / torch.norm(y)
    ang = -torch.angle(x.view(1, -1).conj().matmul(y.view(-1, 1))).item()
    d = torch.norm(x - torch.exp(1j * ang) * y)
    return d

def HyMap_torch(z0, v, w, b):
    N = len(z0)
    fz0 = fft.fft(z0) / np.sqrt(N)
    fz1 = PA_torch(fz0, w)
    frz1 = (1 + b) * fz1 - fz0
    rz1 = fft.ifft(np.sqrt(N) * frz1)
    z1 = fft.ifft(np.sqrt(N) * fz1)
    z2 = PA_torch(rz1, v)
    zout = z0 + z2 - b * z1
    u0 = fft.fft(z0 / np.sqrt(N))
    u0 = PA_torch(u0, w)
    uout = fft.ifft(u0 * np.sqrt(N))
    return zout, fz1, uout

