"""Shared matplotlib styling: thin marks, recessive grid, fixed colors per model."""
import matplotlib.pyplot as plt

PALETTE = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#6250d6", "#e34948"]
BLUE = PALETTE[0]
GRAY = "#8a8984"

# Color follows the model family, never its rank
MODEL_COLORS = {
    "Logistic regression": PALETTE[0],
    "Linear (ridge)": PALETTE[0],
    "Random forest": PALETTE[1],
    "XGBoost": PALETTE[2],
    "XGBoost (Tweedie)": PALETTE[2],
}


def set_plot_style():
    plt.rcParams.update({
        "figure.figsize": (10, 4),
        "figure.dpi": 110,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.edgecolor": "#b5b4ae",
        "axes.grid": True,
        "grid.color": "#e6e5e0",
        "grid.linewidth": 0.8,
        "axes.axisbelow": True,
        "axes.titlesize": 12,
        "axes.titleweight": "bold",
        "axes.titlelocation": "left",
        "axes.labelcolor": "#52514e",
        "xtick.color": "#52514e",
        "ytick.color": "#52514e",
        "lines.linewidth": 2,
        "legend.frameon": False,
        "axes.prop_cycle": plt.cycler(color=PALETTE),
    })
