"""Plot a TSP tour with Matplotlib."""
import matplotlib.pyplot as plt


def plot_route(coordinates, route, output_path, title="TSP route"):
    coords = coordinates
    closed = list(route) + [route[0]]
    fig, ax = plt.subplots(figsize=(6, 6))
    ax.plot(coords[closed, 0], coords[closed, 1], "o-", linewidth=1.5)
    for i, (x, y) in enumerate(coords):
        ax.annotate(str(i), (x, y), xytext=(4, 4), textcoords="offset points", fontsize=8)
    ax.set(title=title, xlabel="x", ylabel="y", xlim=(-.05, 1.05), ylim=(-.05, 1.05), aspect="equal")
    fig.tight_layout()
    fig.savefig(output_path, dpi=160)
    plt.close(fig)
