"""Figure 1 (RQ1): distinct candidate failure modes against pipelines coded.

Reproduces the pgfplots figure in sections/rq1_results.tex.
Run:  python saturation_plot.py   ->  saturation.pdf and saturation.png
"""
import matplotlib.pyplot as plt

# Cumulative distinct candidates after each pipeline that added one, plus the final count.
# The first 10 pipelines were coded as one batch, so the order inside it was not recorded.
pipelines = [10, 13, 14, 26, 34]
distinct = [10, 12, 13, 14, 14]
TOTAL = 34
LAST_NEW = 26                      # last pipeline that added a candidate (CL-14)

BLUE = "#0b3a8c"                   # blue!70!black in the LaTeX version
GREY = "#808080"

plt.rcParams.update({"font.family": "serif", "font.size": 8})
fig, ax = plt.subplots(figsize=(3.5, 1.9))   # one IEEE column wide

# Plateau: pipelines that produced only recurrences
ax.axvspan(LAST_NEW, TOTAL, color="0.85", alpha=0.6, lw=0, zorder=0)
ax.text((LAST_NEW + TOTAL) / 2, 6, f"{TOTAL - LAST_NEW} pipelines,\nrecurrences only",
        ha="center", va="center", fontsize=6.5, color="0.35")

# First batch: order not recorded (dashed)
ax.plot([0, 10], [0, 10], ls=(0, (3, 2)), color=GREY, lw=0.8)

# Discovery curve (step: the count holds until the next pipeline that adds a candidate)
ax.step(pipelines, distinct, where="post", color=BLUE, lw=1.4, zorder=3)
ax.plot(pipelines, distinct, "o", color=BLUE, ms=3, zorder=4)

# Labels for each new candidate
ax.annotate("CL-01–CL-10", (9.6, 10.6), ha="right", fontsize=6.5)
ax.annotate("+CL-11, CL-12", (12.6, 12.8), ha="right", fontsize=6.5)
ax.annotate("+CL-13", (15.5, 13.3), ha="center", va="bottom", fontsize=6.5)
ax.annotate("+CL-14", (26, 14.3), ha="center", va="bottom", fontsize=6.5)

ax.set_xlim(0, TOTAL)
ax.set_ylim(0, 16)
ax.set_xticks([0, 10, 20, 30, 34])
ax.set_yticks([0, 5, 10, 15])
ax.set_xlabel("Pipelines coded (coding order)")
ax.set_ylabel("Distinct candidates")
ax.grid(axis="y", color="0.9", lw=0.6)
ax.set_axisbelow(True)
for side in ("top", "right"):
    ax.spines[side].set_visible(False)

fig.tight_layout()
fig.savefig("saturation.pdf", bbox_inches="tight")
fig.savefig("saturation.png", dpi=300, bbox_inches="tight")
print("Saved saturation.pdf and saturation.png")
