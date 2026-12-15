import matplotlib

matplotlib.use("Agg")  # draw straight to files; no pop-up windows needed

import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.ticker import PercentFormatter, StrMethodFormatter

INK = "#191919"            # text, frontier line and markers
MUTED = "#666666"          # axis labels and ticks
GRID = "#e6e6e6"
SERIES = ["#257de0", "#f47230", "#00b894"]   # blue, orange, aqua
SHARPE_CMAP = LinearSegmentedColormap.from_list("sharpe", ["#cce3fd", "#519ced", "#0e3d7e"])


def _style(ax, title):
    ax.set_title(title, loc="left", fontsize=13, color=INK, pad=12)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(GRID)
    ax.tick_params(colors=MUTED, labelsize=9)
    ax.grid(color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


def plot_efficient_frontier(simulated: pd.DataFrame, frontier: pd.DataFrame,
                            marked: dict, path=None):
    """Cloud of random portfolios (coloured by Sharpe), the efficient frontier,
    and named portfolios marked and labelled directly."""
    fig, ax = plt.subplots(figsize=(9, 6))
    cloud = ax.scatter(simulated["volatility"], simulated["return"],
                       c=simulated["sharpe"], cmap=SHARPE_CMAP, s=5, linewidths=0)
    bar = fig.colorbar(cloud, ax=ax, pad=0.02)
    bar.set_label("Sharpe ratio of random portfolio", color=MUTED)
    bar.outline.set_visible(False)
    bar.ax.tick_params(colors=MUTED, labelsize=9)

    ax.plot(frontier["volatility"], frontier["return"], color=INK, linewidth=2)
    end = frontier.iloc[-1]
    ax.annotate("Efficient frontier", (end["volatility"], end["return"]),
                xytext=(-6, 6), textcoords="offset points", ha="right", color=INK, fontsize=10)

    shapes = ["o", "D", "s", "^"]
    for (name, stats), shape in zip(marked.items(), shapes):
        ax.scatter(stats["volatility"], stats["return"], marker=shape, s=80,
                   color=INK, edgecolors="white", linewidths=2, zorder=3)
        ax.annotate(name, (stats["volatility"], stats["return"]), xytext=(10, -4),
                    textcoords="offset points", color=INK, fontsize=10, zorder=4)

    _style(ax, "10,000 random portfolios vs. the efficient frontier")
    ax.set_xlabel("Annual volatility (risk)", color=MUTED)
    ax.set_ylabel("Expected annual return", color=MUTED)
    ax.xaxis.set_major_formatter(PercentFormatter(1.0, decimals=0))
    ax.yaxis.set_major_formatter(PercentFormatter(1.0, decimals=0))

    if path:
        fig.savefig(path, dpi=150, bbox_inches="tight")
    return fig


def plot_growth(growth: pd.DataFrame, title: str, path=None):
    """One line per portfolio showing the value of the starting investment over time."""
    fig, ax = plt.subplots(figsize=(9, 5.5))
    for name, color in zip(growth.columns, SERIES):
        ax.plot(growth.index, growth[name], color=color, linewidth=2, label=name)
        ax.annotate(f"{name}  ${growth[name].iloc[-1]:,.0f}",
                    (growth.index[-1], growth[name].iloc[-1]),
                    xytext=(8, 0), textcoords="offset points", va="center",
                    color=INK, fontsize=9)

    _style(ax, title)
    ax.set_ylabel("Portfolio value", color=MUTED)
    ax.yaxis.set_major_formatter(StrMethodFormatter("${x:,.0f}"))
    ax.legend(frameon=False, loc="upper left", fontsize=9)

    if path:
        fig.savefig(path, dpi=150, bbox_inches="tight")
    return fig


def plot_fan(bands: pd.DataFrame, title: str, path=None):
    """Fan chart: shaded ranges of simulated outcomes over time, with the median line."""
    years = bands.index / 252
    fig, ax = plt.subplots(figsize=(9, 5.5))

    ax.fill_between(years, bands[5], bands[95], color="#cce3fd", linewidth=0)
    ax.fill_between(years, bands[25], bands[75], color="#84b9f3", linewidth=0)
    ax.plot(years, bands[50], color="#0f4a96", linewidth=2)

    end = bands.iloc[-1]
    labels = {95: "95th percentile", 75: "75th", 50: "Median", 25: "25th", 5: "5th percentile"}
    for pct, name in labels.items():
        ax.annotate(f"{name}  ${end[pct]:,.0f}", (years[-1], end[pct]), xytext=(8, 0),
                    textcoords="offset points", va="center", color=INK, fontsize=9)

    start = bands[50].iloc[0]
    ax.axhline(start, color=MUTED, linewidth=1, linestyle=(0, (4, 3)))
    ax.annotate(f"Starting value ${start:,.0f}", (0, start), xytext=(4, -12),
                textcoords="offset points", color=MUTED, fontsize=9)

    _style(ax, title)
    ax.set_xlabel("Years from today", color=MUTED)
    ax.set_ylabel("Portfolio value", color=MUTED)
    ax.yaxis.set_major_formatter(StrMethodFormatter("${x:,.0f}"))

    if path:
        fig.savefig(path, dpi=150, bbox_inches="tight")
    return fig