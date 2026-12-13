import numpy as np
from scipy.integrate import solve_ivp
import matplotlib.pyplot as plt
from utils import *
from nonlinear_functions import *
from linearized_functions import *

# Force the range of angles to be -pi to pi 
wrap = lambda a: (a + np.pi) % (2 * np.pi) - np.pi

def main():
    t_span = [0,100]
    n_samples = int(round((t_span[1] - t_span[0]) / dt)) + 1 #Number of samples corresponding to the chosen dt
    t_eval = np.linspace(t_span[0],t_span[1],n_samples)

    x0_perturb = np.asarray([0, 1, 0, 0, 0, 0.1])
    nom_trajectory = x_nom(t_eval) # Compute the full nominal trajectory
    nom_meas = y(nom_trajectory) # Get the corresponding nominal measurements 

    # Get full non-linear solution to the ODE with the nominal input 
    nl_sol = solve_ivp(F_NL, t_span, x0_nom + x0_perturb, t_eval=t_eval, method='RK45', rtol=1e-9, atol=1e-11)
    nl_states = nl_sol.y
    nl_meas = y(nl_states)

    # Use the linearized DT system to propagate the solutions (based on Euler integration), assuming zero input perturbations
    x0 = x0_perturb.copy()
    dt_perturb = [x0]
    for t_k in t_eval[:-1]:
        x0 = F(t_k) @ x0
        dt_perturb.append(x0)

    dt_perturb = np.stack(dt_perturb, 1)
    dt_perturb_meas = apply_C(t_eval, dt_perturb) # Get DT measurements (same as CT)
    dt_lin_states = dt_perturb + nom_trajectory
    dt_lin_meas = dt_perturb_meas + nom_meas 

    # Force the range of angles to be -pi to pi 
    for states in (nl_states, dt_lin_states):
        states[[2, 5]] = wrap(states[[2, 5]])
    for meas in (nl_meas, dt_lin_meas):
        meas[[0, 2]] = wrap(meas[[0, 2]])

    plot_labels = [0.1, 12.4, 24.3, 100]
    plot_states(t_eval, nl_states, save_path="saved_results/nonlin_states.png", state_names = state_names, title = "States vs. Time, Full Nonlinear Dynamics Simulation")
    plot_states(t_eval, nl_meas, save_path="saved_results/nonlin_meas.png", state_names = meas_names, plot_labels = plot_labels, title = "Full Nonlinear Model Data Simulation")
    plot_states(t_eval, dt_lin_states, save_path="saved_results/DT_linear_states.png", state_names = state_names,  title = "States vs. Time, Linearized DT Approximate Dynamics Simulation")
    plot_states(t_eval, dt_lin_meas, save_path="saved_results/DT_linear_meas.png", state_names = meas_names, plot_labels = plot_labels, title = "Approximate DT Linearized Model Data Simulation")
    plot_states(t_eval, dt_perturb, save_path="saved_results/DT_perturb_states.png", state_names = perturb_names, title = "Linearized DT approx Perturbations vs Time")

if __name__ == "__main__":
    main()

