"""Figure: grader error against how far the game has gone.

The untrained current score is left out: its error is several times larger and
would flatten the others. It is in report.json.
"""

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

LOOK = {  # name: (label, colour, marker, line)
    "score_fit": ("Score and turn, learned", "#767676", "s", "--"),
    "position": ("Position only", "#0072B2", "o", "-"),
    "history_gru": ("Whole game so far, GRU", "#C44E00", "^", "-"),
    "history_s5": ("Whole game so far, S5", "#8A4F7D", "v", "-"),
    "history_transformer": ("Whole game so far, transformer", "#3B7D4F", "P", "-"),
    "full": ("All hands visible", "#222222", "D", "-."),
}
SPARE = [("#B8860B", "X"), ("#5B5EA6", "*")]
TITLES = {
    "hands": "Against the outcome\ngiven all hands",
    "view": "Against the outcome given\nwhat the player has seen",
    "hints": "Against the outcome, all deals\nthat fit what was seen",
}


def plot_report(result, path):
    rows = [r for r in result["summary"]]
    rows = [r for r in rows if r["bin"] != "all" and r["grader"] != "score"]
    # graders at other learning rates are for choosing the rate, not for the figure
    rows = [r for r in rows if "@" not in r["grader"]]
    found = {r["truth"] for r in rows}
    truths = ["hands", "view" if "view" in found else "hints"]
    names = list(dict.fromkeys(r["grader"] for r in rows))
    plt.rcParams.update({"font.size": 10, "axes.spines.top": False})
    plt.rcParams.update({"axes.spines.right": False, "legend.frameon": False})
    fig, axes = plt.subplots(
        1,
        len(truths),
        figsize=(8, 4.4),
        sharey=True,
        squeeze=False,
        layout="constrained",
    )
    turns = [r["mean_turn"] for r in rows]
    width = (max(turns) - min(turns)) / 80
    spare = iter(SPARE)
    for name in names:
        if name not in LOOK:
            colour, marker = next(spare)
            LOOK[name] = (name, colour, marker, "-")
    for ax, truth in zip(axes[0], truths):
        for i, name in enumerate(names):
            # side by side, so that intervals do not hide each other
            shift = (i - (len(names) - 1) / 2) * width
            label, colour, marker, line = LOOK[name]
            rs = sorted(
                (r for r in rows if r["grader"] == name and r["truth"] == truth),
                key=lambda r: r["mean_turn"],
            )
            ax.errorbar(
                [r["mean_turn"] + shift for r in rs],
                [r["rmse"] for r in rs],
                yerr=[r["ci95"] or 0 for r in rs],
                label=label, color=colour, marker=marker, linestyle=line,
                markersize=5, linewidth=1.5, capsize=2, elinewidth=0.8,
            )  # fmt: skip
        ax.set_title(TITLES[truth], loc="left", fontsize=10)
        ax.set_xlabel("Moves played so far")
        ax.margins(0.06)
        ax.set_ylim(bottom=0)
        ax.grid(axis="y", alpha=0.25, linewidth=0.6)
    units = {"catan": "chance to win", "hanabi": "points", "overcooked": "soups"}
    units["smax"] = units["catan"]
    unit = units[result["config"]["game"]]
    axes[0][0].set_ylabel(f"Grader error ({unit}, RMS)")
    first = result["summary"][0]
    note = (
        f"Bars: 95% interval over {first['n']} {first['interval_over']}"
        if first["ci95"] is not None
        else "One run, no interval"
    )
    fig.suptitle(
        "  |  ".join(x for x in (result["label"], note) if x),
        x=0.01, ha="left", fontsize=10,
    )  # fmt: skip
    fig.legend(
        *axes[0][0].get_legend_handles_labels(), loc="outside lower center", ncols=3
    )
    fig.savefig(path, dpi=200)
    plt.close(fig)
    return fig
