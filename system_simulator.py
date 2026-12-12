import numpy as np
from scipy.integrate import solve_ivp
import matplotlib.pyplot as plt
from utils import *
from nonlinear_functions import *
from linearized_functions import *


def main():
    n_samples = 1000
    t_span = [0,100]
    t_eval = np.linspace(t_span[0],t_span[1],n_samples)

    x0_perturb = np.asarray([0, 1, 0, 0, 0, 0.1])
    nom_trajectory = x_nom(t_eval) # Compute the full nominal trajectory
    nom_meas = y(nom_trajectory) # Get the corresponding nominal measurements 

    # Get full non-linear solution to the ODE with the nominal input 
    nl_sol = solve_ivp(F_NL, t_span, x0_nom + x0_perturb, t_eval=t_eval, method='RK45', rtol=1e-9, atol=1e-11)
    nl_states = nl_sol.y
    nl_meas = y(nl_states)

    # Get the linearized solution by propagating the perturbations through the linearized CT system
    # assuming input perturbations = 0
    perturb_sol = solve_ivp(apply_A, t_span, x0_perturb, t_eval=t_eval, method='RK45', rtol=1e-9, atol=1e-11)
    perturb_states = perturb_sol.y
    perturb_meas = apply_C(t_eval, perturb_states) 

    lin_states = perturb_states + nom_trajectory
    lin_meas = perturb_meas + nom_meas 

    # Force the range of angles to be -pi to pi 
    nl_states[2] = np.angle(np.exp(1j*nl_states[2]))
    nl_states[5] = np.angle(np.exp(1j*nl_states[5]))
    nl_meas[2] = np.angle(np.exp(1j*nl_meas[2]))
    nl_meas[0] = np.angle(np.exp(1j*nl_meas[0]))
    lin_states[2] = np.angle(np.exp(1j*lin_states[2]))
    lin_states[5] = np.angle(np.exp(1j*lin_states[5]))
    lin_meas[2] = np.angle(np.exp(1j*lin_meas[2]))
    lin_meas[0] = np.angle(np.exp(1j*lin_meas[0]))

    plot_labels = [0.1, 12.4, 24.3, 100]

    plot_states(t_eval, nl_states, save_path="saved_results/nonlin_states.png", state_names = state_names, title = "States vs. Time, Full Nonlinear Dynamics Simulation")
    plot_states(t_eval, nl_meas, save_path="saved_results/nonlin_meas.png", state_names = meas_names, plot_labels = plot_labels, title = "Full Nonlinear Model Data Simulation")
    plot_states(t_eval, lin_states, save_path="saved_results/linear_states.png", state_names = state_names,  title = "States vs. Time, Linearized Approximate Dynamics Simulation")
    plot_states(t_eval, lin_meas, save_path="saved_results/linear_meas.png", state_names = meas_names, plot_labels = plot_labels, title = "Approximate Linearized Model Data Simulation")
    plot_states(t_eval, perturb_states, save_path="saved_results/perturb_states.png", state_names = perturb_names, title = "Linearized approx Perturbations vs Time")

if __name__ == "__main__":
    main()

