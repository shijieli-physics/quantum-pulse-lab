"""Run the default virtual experiment and optionally render the README figure."""
import argparse
from pathlib import Path

from quantum_pulse_lab.virtual_lab import VirtualLab


def plot(lab, path):
    import numpy as np
    from matplotlib.figure import Figure
    from matplotlib.ticker import PercentFormatter

    first, best = lab.shots[0], lab.best
    ink, muted, blue, orange = "#14253f", "#465b74", "#4c46d8", "#c35416"
    fig = Figure(figsize=(12, 4.85), facecolor="white")
    left, right = fig.subplots(1, 2, gridspec_kw={"width_ratios": [1.47, 1]})
    fig.subplots_adjust(left=.075, right=.974, top=.694, bottom=.166, wspace=.255)
    fig.text(.026, .894, "Correcting a Gaussian π pulse", fontsize=19, weight="bold", color=ink)
    fig.text(.028, .822, "Virtual photodiode   /   12 µs pulse   /   20 MSa/s   /   Seed 17",
             fontsize=11, color=muted)
    fig.text(.973, .885, f"{first.rmse:.2%}  →  {best.rmse:.2%}",
             ha="right", fontsize=19, weight="bold", color=blue)
    fig.text(.973, .822, "Power RMSE relative to full scale", ha="right", fontsize=11, color=muted)
    for ax in (left, right):
        ax.spines[["top", "right", "left"]].set_visible(False)
        ax.spines["bottom"].set_color("#cad3e2")
        ax.tick_params(length=0, pad=6, labelsize=10, colors=muted)
        ax.grid(axis="y", color="#e0e7ef", linewidth=.8)
        ax.set_axisbelow(True)
        ax.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
    times = lab.time_us + .5e6 * lab.sim.dt
    left.plot(times, first.measured, color=orange, lw=2.1, label="First shot")
    left.plot(times, best.measured, color=blue, lw=2.1, label=f"Shot {best.number}")
    left.plot(times, lab.target, color=ink, ls=(0, (4, 3)), lw=1.35, label="Target")
    left.set(xlim=(0, lab.sim.edges_s[-1]*1e6), ylim=(-.012, .72), yticks=np.arange(0, .71, .1))
    left.set_xlabel("Time (µs)", color=muted, labelpad=10)
    left.set_title("Detected power", loc="left", weight="bold", color=ink, fontsize=12, pad=12)
    left.legend(frameon=False, loc="upper right", bbox_to_anchor=(1, 1.155), ncol=3,
                columnspacing=1.15, fontsize=9.5, labelcolor=ink, borderaxespad=0)
    shots = np.arange(1, len(lab.shots)+1)
    right.plot(shots, [s.rmse for s in lab.shots], color=blue, lw=2.2, marker="o", ms=6,
               mec="white", mew=1.0)
    right.axhline(lab.tolerance, color="#087965", lw=1.2, ls="--")
    right.text(1.05, lab.tolerance+.003, f"Goal  {lab.tolerance:.1%}", color="#087965", fontsize=10)
    right.set_title("Tracking error", loc="left", weight="bold", color=ink, fontsize=12, pad=12)
    right.set(xlim=(.8, len(shots)+.2), ylim=(0, .14), xticks=shots, yticks=np.arange(0, .141, .02))
    right.set_xlabel("Virtual shot", color=muted, labelpad=10)
    fig.savefig(path, dpi=160, metadata={"Software": "Quantum Pulse Lab"})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plot", type=Path, help="PNG output path (requires the plot extra)")
    parser.add_argument("--report", type=Path, help="Optional full ZIP report")
    args = parser.parse_args()
    lab = VirtualLab(seed=17, profile="Nominal", budget=12, tolerance=.005)
    print("Shot   Power RMSE (% FS)   Centroid lag (µs)")
    while not lab.stop_reason:
        shot = lab.step("Adaptive ILC")
        print(f"{shot.number:>4}   {shot.rmse:>17.3%}   {shot.lag_us:>17.3f}")
    print(f"{lab.stop_reason}. Best observed shot: {lab.best.number}.")
    if args.report:
        lab.export(args.report)
    if args.plot:
        plot(lab, args.plot)


if __name__ == "__main__":
    main()
