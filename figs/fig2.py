import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
import matplotlib.patheffects as pe
import numpy as np

# ── Colour palette ──────────────────────────────────────────────────────────
BG          = "#0F1117"
HEADER_BG   = "#1A1D2E"
ACCENT      = "#4F8EF7"        # blue
ACCENT2     = "#7C5CBF"        # purple
GREEN       = "#3EC9A7"
ORANGE      = "#F5A623"
CARD_BG     = "#1E2235"
CARD_BORDER = "#2E3455"
TEXT_LIGHT  = "#E8EAF6"
TEXT_DIM    = "#8892B0"
TEXT_LABEL  = "#CDD5F3"
LINE_COLOR  = "#3A4066"

# ── Layout constants ─────────────────────────────────────────────────────────
FW, FH = 16, 10          # figure inches
fig = plt.figure(figsize=(FW, FH), facecolor=BG)
ax  = fig.add_axes([0, 0, 1, 1])
ax.set_xlim(0, FW)
ax.set_ylim(0, FH)
ax.axis("off")
ax.set_facecolor(BG)

# ── Helpers ──────────────────────────────────────────────────────────────────
def card(x, y, w, h, color=CARD_BG, border=CARD_BORDER, radius=0.18, lw=1.2, zorder=3):
    box = FancyBboxPatch((x, y), w, h,
                         boxstyle=f"round,pad=0,rounding_size={radius}",
                         linewidth=lw, edgecolor=border,
                         facecolor=color, zorder=zorder)
    ax.add_patch(box)
    return box

def accent_bar(x, y, w, h=0.05, color=ACCENT, zorder=4):
    bar = FancyBboxPatch((x, y), w, h,
                         boxstyle="round,pad=0,rounding_size=0.03",
                         linewidth=0, facecolor=color, zorder=zorder)
    ax.add_patch(bar)

def label(x, y, txt, size=9, color=TEXT_LIGHT, ha="center", va="center",
          weight="normal", zorder=5, alpha=1.0):
    ax.text(x, y, txt, fontsize=size, color=color, ha=ha, va=va,
            fontweight=weight, zorder=zorder, alpha=alpha,
            fontfamily="DejaVu Sans")

def connector(x1, y1, x2, y2, color=LINE_COLOR, lw=1.0, style="arc3,rad=0"):
    ax.annotate("", xy=(x2, y2), xytext=(x1, y1),
                arrowprops=dict(arrowstyle="-", color=color,
                                lw=lw, connectionstyle=style),
                zorder=2)

# ─────────────────────────────────────────────────────────────────────────────
# HEADER
# ─────────────────────────────────────────────────────────────────────────────
header = FancyBboxPatch((0, FH - 1.25), FW, 1.25,
                        boxstyle="square,pad=0",
                        linewidth=0, facecolor=HEADER_BG, zorder=1)
ax.add_patch(header)

# thin gradient stripe under header
for i, c in enumerate(np.linspace(0, 1, 120)):
    col = plt.cm.cool(0.3 + 0.5 * c)
    ax.axhline(FH - 1.25 - i * 0.003, color=col, lw=1.5, alpha=0.25, zorder=2)

# Logo-ish circle
circ = plt.Circle((0.85, FH - 0.62), 0.30, color=ACCENT, zorder=4, alpha=0.15)
ax.add_patch(circ)
circ2 = plt.Circle((0.85, FH - 0.62), 0.20, color=ACCENT, zorder=4, alpha=0.25)
ax.add_patch(circ2)
label(0.85, FH - 0.62, "Σ", size=14, color=ACCENT, weight="bold", zorder=5)

label(FW / 2, FH - 0.45, "scikit-covtest", size=22, color=TEXT_LIGHT,
      weight="bold", zorder=5)
label(FW / 2, FH - 0.92, "Repository Structure  ·  Covariance Matrix Hypothesis Testing",
      size=10, color=TEXT_DIM, zorder=5)

# ─────────────────────────────────────────────────────────────────────────────
# ROOT NODE
# ─────────────────────────────────────────────────────────────────────────────
ROOT_X, ROOT_Y = FW / 2, FH - 2.05
RW, RH = 2.8, 0.72

card(ROOT_X - RW/2, ROOT_Y - RH/2, RW, RH,
     color="#1C2544", border=ACCENT, lw=2.2, radius=0.22, zorder=3)
accent_bar(ROOT_X - RW/2 + 0.12, ROOT_Y - RH/2 + 0.05, RW - 0.24, color=ACCENT)
label(ROOT_X, ROOT_Y + 0.08, "scikit-covtest/", size=12,
      color=ACCENT, weight="bold")
label(ROOT_X, ROOT_Y - 0.20, "Root package", size=8, color=TEXT_DIM)

# ─────────────────────────────────────────────────────────────────────────────
# SECTION definitions
# ─────────────────────────────────────────────────────────────────────────────
# Two rows: top row = covtest sub-modules (6), bottom row = support dirs (3)

SECTION_Y_TOP = FH - 4.30   # centre-y of top row cards
SECTION_Y_BOT = FH - 7.20   # centre-y of bottom row cards

CW, CH = 2.05, 1.55   # card width / height

# (label, sublabel, icon, accent_color, x_centre)
top_sections = [
    ("covtest/\nmethods",      "Hypothesis Tests",    "H₀",  ACCENT,  2.00),
    ("covtest/\nmultiplicity", "Multiple Testing",    "⊕",   ACCENT2, 4.20),
    ("covtest/\nsimulation",   "Data Generation",     "∿",   GREEN,   6.40),
    ("covtest/\ndiagnostics",  "Assumption Testing",  "✓",   ORANGE,  8.60),
    ("covtest/\ndatasets",     "Included Data",       "▦",   ACCENT,  10.80),
    ("covtest/\nplotting",     "Visualization",       "◈",   ACCENT2, 13.00),
]

bot_sections = [
    ("tutorials",     "Usage Examples",   "▶",  GREEN,   4.30),
    ("benchmarks",    "Method Evaluation","▷",  ORANGE,  8.00),
    ("API reference", "Function Docs",    "{}",  ACCENT,  11.70),
]

def draw_section(cx, cy, cw, ch, folder, sublabel, icon, color):
    bx, by = cx - cw/2, cy - ch/2
    card(bx, by, cw, ch, color=CARD_BG, border=color, lw=1.5, zorder=3)
    # top accent bar
    accent_bar(bx + 0.08, by + ch - 0.10, cw - 0.16, h=0.06, color=color)
    # icon circle
    ic = plt.Circle((bx + 0.38, by + ch - 0.38), 0.20,
                    color=color, alpha=0.18, zorder=4)
    ax.add_patch(ic)
    label(bx + 0.38, by + ch - 0.38, icon, size=11, zorder=5)
    # folder name (may be multi-line)
    lines = folder.split("\n")
    if len(lines) == 2:
        label(cx, cy + 0.16, lines[0], size=9, color=TEXT_LABEL, weight="bold")
        label(cx, cy - 0.06, lines[1], size=9, color=TEXT_LABEL, weight="bold")
    else:
        label(cx, cy + 0.08, folder, size=9.5, color=TEXT_LABEL, weight="bold")
    # sublabel
    label(cx, by + 0.26, sublabel, size=7.5, color=TEXT_DIM)

# ─────────────────────────────────────────────────────────────────────────────
# CONNECTOR LINES: root → section
# ─────────────────────────────────────────────────────────────────────────────
root_bottom = ROOT_Y - RH / 2

# horizontal bus line for top row
BUS_Y_TOP = SECTION_Y_TOP + CH / 2 + 0.22
connector(ROOT_X, root_bottom, ROOT_X, BUS_Y_TOP + 0.15,
          color=ACCENT, lw=1.5)

for cx, *_ in [(s[4], ) for s in top_sections]:
    connector(ROOT_X, BUS_Y_TOP + 0.14, cx, BUS_Y_TOP,
              color=LINE_COLOR, lw=0.8)
    connector(cx, BUS_Y_TOP, cx, SECTION_Y_TOP + CH / 2,
              color=LINE_COLOR, lw=0.8)

# Horizontal bus line for bottom row
BUS_Y_BOT = SECTION_Y_BOT + CH / 2 + 0.22
connector(ROOT_X, root_bottom, ROOT_X, BUS_Y_BOT + 0.62,
          color=ACCENT2, lw=1.5)
for cx, *_ in [(s[4], ) for s in bot_sections]:
    connector(ROOT_X, BUS_Y_BOT + 0.61, cx, BUS_Y_BOT,
              color=LINE_COLOR, lw=0.8)
    connector(cx, BUS_Y_BOT, cx, SECTION_Y_BOT + CH / 2,
              color=LINE_COLOR, lw=0.8)

# Draw a subtle horizontal bar as the "bus"
ax.plot([top_sections[0][4], top_sections[-1][4]],
        [BUS_Y_TOP, BUS_Y_TOP], color=LINE_COLOR, lw=0.8, zorder=2)
ax.plot([bot_sections[0][4], bot_sections[-1][4]],
        [BUS_Y_BOT, BUS_Y_BOT], color=LINE_COLOR, lw=0.8, zorder=2)

# ─────────────────────────────────────────────────────────────────────────────
# DRAW SECTIONS
# ─────────────────────────────────────────────────────────────────────────────
for folder, sublabel, icon, color, cx in top_sections:
    draw_section(cx, SECTION_Y_TOP, CW, CH, folder, sublabel, icon, color)

for folder, sublabel, icon, color, cx in bot_sections:
    draw_section(cx, SECTION_Y_BOT, CW, CH, folder, sublabel, icon, color)

# ─────────────────────────────────────────────────────────────────────────────
# ROW LABELS
# ─────────────────────────────────────────────────────────────────────────────
label(0.55, SECTION_Y_TOP + CH / 2 - 0.05, "Core\nModules",
      size=7, color=ACCENT, ha="center", weight="bold", alpha=0.8)
label(0.55, SECTION_Y_BOT + CH / 2 - 0.05, "Docs &\nEvals",
      size=7, color=ACCENT2, ha="center", weight="bold", alpha=0.8)

# thin left border for each row
ax.plot([0.22, 0.22],
        [SECTION_Y_TOP - CH / 2 - 0.05, SECTION_Y_TOP + CH / 2 + 0.05],
        color=ACCENT, lw=2, alpha=0.5, zorder=2)
ax.plot([0.22, 0.22],
        [SECTION_Y_BOT - CH / 2 - 0.05, SECTION_Y_BOT + CH / 2 + 0.05],
        color=ACCENT2, lw=2, alpha=0.5, zorder=2)

# ─────────────────────────────────────────────────────────────────────────────
# FOOTER
# ─────────────────────────────────────────────────────────────────────────────
foot = FancyBboxPatch((0, 0), FW, 0.42,
                      boxstyle="square,pad=0",
                      linewidth=0, facecolor=HEADER_BG, zorder=1)
ax.add_patch(foot)
label(FW / 2, 0.21,
      "github.com/your-org/scikit-covtest  ·  Apache 2.0 License",
      size=8, color=TEXT_DIM)

# ─────────────────────────────────────────────────────────────────────────────
# SAVE
# ─────────────────────────────────────────────────────────────────────────────
OUT = "scikit_covtest_repo_structure.pdf"
fig.savefig(OUT, dpi=200, bbox_inches="tight", facecolor=BG)
print(f"Saved → {OUT}")
plt.close(fig)
