import numpy as np
import matplotlib.pyplot as plt

def plot_states(t_range, x, save_path=None, state_names=None, plot_labels=None, title=None):
    n = x.shape[0]
    fig, ax = plt.subplots(n, 1, figsize=(8, 1.1 * n), sharex=True, squeeze=False)
    ax = ax.ravel()

    # Reserve extra top margin for suptitle without shifting subplots across titled runs
    top_margin = 0.88 if title is not None else 0.95
    fig.subplots_adjust(left=0.20, right=0.96, top=top_margin, bottom=0.08, hspace=0.25)

    for i in range(n):
        ax[i].plot(t_range, x[i])
        ax[i].grid(True)
        # Add vertical headroom inside each subplot so top-peak annotations don't spill above the spine
        ax[i].margins(y=0.22)

        if state_names is not None:
            ax[i].set_ylabel(state_names[i])
            ax[i].yaxis.set_label_coords(-0.10, 0.5)

        if plot_labels is not None:
            for label_t in plot_labels:
                target_y = np.interp(label_t, t_range, x[i])

                ax[i].plot(label_t, target_y, 'ro')
                ax[i].annotate(
                    f'({label_t:.1f}, {target_y:.2f})',
                    xy=(label_t, target_y),
                    xytext=(0, 7),
                    textcoords='offset points',
                    ha='center',
                    fontsize=7,
                    color = 'blue'
                )

    ax[-1].set_xlabel("Time (secs)")

    if title is not None:
        # Center title horizontally over the subplot column rather than the whole figure
        fig.suptitle(title, x=0.58, y=0.93, fontsize=14)

    if save_path is not None:
        fig.savefig(save_path, dpi=150)
    plt.close(fig)