import numpy as np
from nonlinear_functions import *

# Linearized CT A matrix around nominal trajectory (A~ in the slides)
def A(t):
    if np.isscalar(t):
        A = np.zeros((N,N))
    else:
        l = t.size
        A = np.zeros((N,N,l))

    xi_g, eta_g, theta_g, xi_a, eta_a, theta_a = x_nom(t)
    vg, phi_g, va, omega_a = u_nom

    A[0,2] = -vg * sin(theta_g)
    A[1,2] =  vg * cos(theta_g)
    A[3,5] = -va * sin(theta_a)
    A[4,5] =  va * cos(theta_a)

    return A

# Linearized CT B matrix around nominal trajectory (B~ in the slides)
def B(t):
    if np.isscalar(t):
        B = np.zeros((N,P))
    else:
        l = t.size
        B = np.zeros((N,P,l))

    xi_g, eta_g, theta_g, xi_a, eta_a, theta_a = x_nom(t)
    vg, phi_g, va, omega_a = u_nom

    B[0,0] = cos(theta_g)
    B[1,0] = sin(theta_g)
    B[2,0] = tan(phi_g) / L
    B[2,1] = vg / ( L * cos(phi_g) ** 2 ) 
    B[3,2] = cos(theta_a)
    B[4,2] = sin(theta_a)
    B[5,3] = 1 

    return B

# Linearized CT C matrix around nominal trajectory (C~ in the slides)
def C(t):
    if np.isscalar(t):
        C = np.zeros((M,N))
    else:
        l = t.size
        C = np.zeros((M,N,l))

    xi_g, eta_g, theta_g, xi_a, eta_a, theta_a = x_nom(t)

    vg, phi_g, va, omega_a = u_nom

    d_xi = xi_a - xi_g
    d_eta = eta_a - eta_g
    d = np.sqrt(d_eta ** 2 + d_xi ** 2) 

    C[0,0] = d_eta / d**2
    C[0,1] = -d_xi / d**2
    C[0,2] = -1
    C[0,3] = -d_eta / d**2 
    C[0,4] = d_xi / d**2

    C[1,0] = -d_xi / d
    C[1,1] = -d_eta / d
    C[1,2] = 0
    C[1,3] = d_xi / d
    C[1,4] = d_eta / d

    C[2,:] = C[0,:]
    C[2,5] = -1 
    C[2,2] = 0 

    C[3,3] = 1
    C[4,4] = 1

    return C


# Linearized system definition, so we can get the linearized solution
def apply_A(t,x):
    return A(t) @ x 

# Linearized measurement equation (set up to measure a batch of states at once)
def apply_C(t,x):
    print(x.shape)
    print(C(t).shape)
    return np.einsum("ji...,i...->j...", C(t), x) 


# The functions below are the discrete time versions of the F, G, H matrices
# The input is actually a continuous time parameter t because it is more flexible this way
# But once the time interval is discretized, we can simply pass t_k into this to get
# F_k, G_k, H_k.

# Linearized DT F matrix around nominal trajectory (F~ in the slides)
def F(t):
    return np.eye((N,N)) + dt * A(t)

# Linearized DT G matrix around nominal trajectory (G~ in the slides)
def G(t):
    return dt * B(t)

# Linearized DT G matrix around nominal trajectory (G~ in the slides)
# This is the same as the linearized measurement matrix C
def H(t):
    return C(t)

# The process noise matrix Gamma is the identity. The following function is the discretized
# Omega_k matrix in the slides of lec 24.
def Omega(t):
    return dt * Gamma(t)








