import torch
import torch.nn as nn
import numpy as np
from scipy.sparse import diags
from scipy.sparse.linalg import spsolve


class PINN(nn.Module):
    def __init__(self, layers):
        super().__init__()
        net = []
        for i in range(len(layers) - 2):
            net.append(nn.Linear(layers[i], layers[i+1]))
            net.append(nn.Tanh())
        net.append(nn.Linear(layers[-2], layers[-1]))
        self.net = nn.Sequential(*net)

        # Xavier initialization helps training stability
        for m in self.net:
            if isinstance(m, nn.Linear):
                nn.init.xavier_normal_(m.weight)
                nn.init.zeros_(m.bias)

    def forward(self, x, y): # some slight modifications since it's now x and y
        # concatenate x and y into one input (v1, v2)
        xy = torch.cat([x, y], dim=1)
        return self.net(xy)

def solve_poisson_fdm(Nx=100, f_func=None):
    L = 1.0
    dx = L / (Nx - 1)
    x = np.linspace(0, L, Nx)
    y = np.linspace(0, L, Nx)
    X, Y = np.meshgrid(x, y)
    
    N_int = Nx - 2
    main_diag = -4 * np.ones(N_int**2)
    side_diag = np.ones(N_int**2 - 1)
    side_diag[np.arange(1, N_int**2) % N_int == 0] = 0
    up_down_diag = np.ones(N_int**2 - N_int)
    
    matrix = diags([main_diag, side_diag, side_diag, up_down_diag, up_down_diag],
              [0, -1, 1, -N_int, N_int], shape=(N_int**2, N_int**2))
    
    f_val = f_func(X[1:-1, 1:-1], Y[1:-1, 1:-1]).flatten()
    rhs = (dx**2) * f_val
    u_int = spsolve(matrix, rhs).reshape(N_int, N_int)
    
    U = np.zeros((Nx, Nx))
    U[1:-1, 1:-1] = u_int
    return X, Y, U


def grad(outputs, inputs):
    return torch.autograd.grad(
        outputs, inputs, 
        grad_outputs=torch.ones_like(outputs), 
        create_graph=True
    )[0]

def sample_collocation(Nf, device):
    x_f = torch.rand(Nf, 1, device=device).requires_grad_(True)
    y_f = torch.rand(Nf, 1, device=device).requires_grad_(True)
    return x_f, y_f

def sample_boundary(Nb, device):
    p = torch.rand(Nb, 1, device=device)
    z, o = torch.zeros(Nb, 1, device=device), torch.ones(Nb, 1, device=device)
    xb = torch.cat([z, o, p, p], dim=0)
    yb = torch.cat([p, p, z, o], dim=0)
    return xb, yb