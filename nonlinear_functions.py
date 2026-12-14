import numpy as np
from numpy import cos, sin, tan, atan2
from scipy.integrate import solve_ivp
from utils import *

L = 0.5
PI = np.pi 
N = 6 #Number of states
M = 5 #Number of measurements 
P = 4 #Number of inputs 
dt = 0.1 #Discretization time step

phi_g_range = (-5*PI/12, 5*PI/12)
omega_g_range = (-PI/6, PI/6)
v_g_range = (-3, 3)
v_a_range = (-10,20)

# Nominal inputs
u_nom = np.asarray([2.0, -PI/18, 12.0, PI/25])

# Nominal initial value 
x0_nom = np.asarray([10.0, 0.0, PI/2, -60.0, 0.0, -PI/2])

state_names = [r"$\xi_g$ (m)", r"$\eta_g$ (m)", r"$\theta_g$ (rads)", r"$\xi_a$ (m)", r"$\eta_a$ (m)", r"$\theta_a$ (rads)"]
perturb_names = [r"$\delta$" + s for s in state_names]
meas_names = [r"$\gamma_{ag}$ (rads)", r"$\rho_{ga}$ (m)", r"$\gamma_{ga}$ (rads)", r"$\xi_a$ (m)", r"$\eta_a$ (m)"]

# Non-linear vector field for UGV and UAV, assuming nominal inputs
def F_NL(t, x):
    xi_g, eta_g, theta_g, xi_a, eta_a, theta_a = x
    vg, phi_g, va, omega_a = u_nom

    x_dot = np.zeros((N,))
    x_dot[0] = vg * cos(theta_g)
    x_dot[1] = vg * sin(theta_g)
    x_dot[2] = (vg / L) * tan(phi_g)
    x_dot[3] = va * cos(theta_a)
    x_dot[4] = va * sin(theta_a)
    x_dot[5] = omega_a

    return x_dot

# Nonlinear measurement 
def y(x):
    x = np.asarray(x)
    is_1d = (x.ndim == 1)
    if is_1d:
        x = x[:, np.newaxis]

    xi_g, eta_g, theta_g, xi_a, eta_a, theta_a = x
    xi_diff, eta_diff = xi_g - xi_a, eta_g - eta_a

    out = np.zeros((M, x.shape[1]))
    out[0] = atan2(-eta_diff, -xi_diff) - theta_g
    out[1] = np.sqrt(xi_diff ** 2 + eta_diff ** 2)
    out[2] = atan2(eta_diff, xi_diff) - theta_a
    out[3] = xi_a
    out[4] = eta_a

    return out[:, 0] if is_1d else out

# Gamma(t) is the process noise transformation in the CT nonlinear model
# In our case it is the identity
def Gamma(t):
    return np.eye(N)

# Define the explicit solution for the nominal trajectory
# This was obtained by simply integrating the ODE with 
# nominal inputs. We can then plug this into the Jacobians
def x_nom(t):
    vg, phi_g, va, omega_a = u_nom

    xi_g_0, eta_g_0, theta_g_0, xi_a_0, eta_a_0, theta_a_0 = x0_nom

    K = vg * tan(phi_g) / L

    theta_g = theta_g_0 + K * t
    xi_g = xi_g_0 + vg * (sin(theta_g) - sin(theta_g_0)) / K
    eta_g = eta_g_0 - vg * (cos(theta_g) - cos(theta_g_0))  / K

    theta_a = theta_a_0 + omega_a * t
    xi_a = xi_a_0 + va * (sin(theta_a) - sin(theta_a_0)) / omega_a
    eta_a = eta_a_0 - va * (cos(theta_a) - cos(theta_a_0)) / omega_a

    return np.stack([xi_g, eta_g, theta_g, xi_a, eta_a, theta_a])


# Predict the solution after time t, given initial value x0 
# This function simply propagates x0 through the non-linear system
# assuming nominal inputs.
def pred(t,x0):
    t_span = [0,t]
    t_eval = [t]
    solution = solve_ivp(F_NL, t_span, x0, t_eval=t_eval, method='RK45', rtol=1e-9, atol=1e-11)
    return solution.y
