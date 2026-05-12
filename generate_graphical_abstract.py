#!/usr/bin/env python3
"""
Generate graphical abstract for the paper:
"Multi-Objective Hybrid Optimization for Racing Motorcycle Hybrid Powertrain
 Energy Management"

Target: Sustainable Energy Technologies and Assessments (SETA) -- Elsevier
Specs: min 531px width at 300 DPI, ~2:1 landscape, self-explanatory, clean.

Layout:
  LEFT:   Three optimization components stacked (NSGA-II -> Bayesian -> SAC)
  CENTER: Racing motorcycle with hybrid powertrain (ICE + Motor + Battery)
  RIGHT:  Key results in clean boxes
"""

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, Polygon
from matplotlib.path import Path
import matplotlib.patheffects as pe
import numpy as np
import os

# --------------------------------------------------------------------------
# Okabe-Ito inspired colour palette (accessible)
# --------------------------------------------------------------------------
C_DARK_BLUE   = "#0072B2"
C_LIGHT_BLUE  = "#56B4E9"
C_TEAL        = "#009E73"
C_GREEN       = "#44AA99"
C_ORANGE      = "#E69F00"
C_VERMILLION  = "#D55E00"
C_GREY        = "#999999"
C_DARK_GREY   = "#444444"
C_LIGHT_GREY  = "#F0F0F0"
C_MED_GREY    = "#CCCCCC"
C_WHITE       = "#FFFFFF"
C_NEAR_BLACK  = "#2D2D2D"

# --------------------------------------------------------------------------
# Figure setup: 2:1 landscape, 531px min width at 300 DPI => ~1.77 in min
# We use 10 x 5 inches at 300 DPI = 3000 x 1500 px (well above minimum)
# --------------------------------------------------------------------------
fig_w, fig_h = 10.0, 5.0
fig, ax = plt.subplots(1, 1, figsize=(fig_w, fig_h), dpi=300)
ax.set_xlim(0, 10)
ax.set_ylim(0, 5)
ax.set_aspect("equal")
ax.axis("off")
fig.patch.set_facecolor(C_WHITE)

# --------------------------------------------------------------------------
# Helper functions
# --------------------------------------------------------------------------
def rounded_box(ax, x, y, w, h, text, facecolor, edgecolor, fontsize=9,
                fontweight="bold", textcolor=C_WHITE, alpha=1.0, linewidth=1.5,
                boxstyle="round,pad=0.1", zorder=3):
    """Draw a rounded rectangle with centred text."""
    box = FancyBboxPatch(
        (x, y), w, h,
        boxstyle=boxstyle,
        facecolor=facecolor, edgecolor=edgecolor,
        linewidth=linewidth, alpha=alpha, zorder=zorder,
        mutation_scale=0.3
    )
    ax.add_patch(box)
    lines = text.split("\n")
    total_h = len(lines) * fontsize * 0.012
    for i, line in enumerate(lines):
        line_y = y + h / 2 + total_h / 2 - (i + 0.5) * fontsize * 0.012
        ax.text(x + w / 2, line_y, line,
                ha="center", va="center",
                fontsize=fontsize, fontweight=fontweight,
                color=textcolor, zorder=zorder + 1,
                fontfamily="serif")
    return box


def arrow_down(ax, x, y1, y2, color=C_DARK_GREY, lw=2.0):
    """Draw a downward arrow."""
    ax.annotate(
        "", xy=(x, y2), xytext=(x, y1),
        arrowprops=dict(
            arrowstyle="->,head_width=0.25,head_length=0.15",
            color=color, lw=lw, connectionstyle="arc3,rad=0"
        ),
        zorder=5
    )


def arrow_right(ax, x1, y1, x2, y2, color=C_DARK_GREY, lw=2.0,
                connectionstyle="arc3,rad=0"):
    """Draw a rightward arrow."""
    ax.annotate(
        "", xy=(x2, y2), xytext=(x1, y1),
        arrowprops=dict(
            arrowstyle="->,head_width=0.3,head_length=0.18",
            color=color, lw=lw, connectionstyle=connectionstyle
        ),
        zorder=5
    )


def draw_down_triangle(ax, x, y, size=0.08, color=C_TEAL):
    """Draw a small downward triangle marker."""
    tri = plt.Polygon([
        [x, y - size],
        [x - size * 0.8, y + size * 0.6],
        [x + size * 0.8, y + size * 0.6],
    ], closed=True, facecolor=color, edgecolor="none", zorder=10)
    ax.add_patch(tri)


def draw_lightning(ax, x, y, size=0.12, color=C_ORANGE):
    """Draw a small lightning bolt."""
    pts = np.array([
        [x - size * 0.3, y + size],
        [x + size * 0.1, y + size * 0.1],
        [x + size * 0.3, y + size * 0.15],
        [x - size * 0.1, y - size],
        [x - size * 0.05, y - size * 0.05],
        [x - size * 0.35, y + size * 0.0],
    ])
    bolt = plt.Polygon(pts, closed=True, facecolor=color, edgecolor="none", zorder=10)
    ax.add_patch(bolt)


def draw_checkmark(ax, x, y, size=0.1, color=C_VERMILLION, lw=2.5):
    """Draw a small checkmark."""
    ax.plot(
        [x - size * 0.6, x - size * 0.1, x + size * 0.7],
        [y, y - size * 0.5, y + size * 0.6],
        color=color, lw=lw, solid_capstyle="round", zorder=10
    )


def draw_motorcycle(ax, cx, cy, scale=1.0):
    """Draw a stylized racing motorcycle silhouette (side view, facing right)."""
    s = scale

    # --- Wheels ---
    wheel_r = 0.32 * s
    front_wx = cx - 0.85 * s
    rear_wx = cx + 0.85 * s
    wheel_y = cy - 0.40 * s

    for wx in [front_wx, rear_wx]:
        # Tire
        tire = plt.Circle((wx, wheel_y), wheel_r,
                          fill=True, facecolor=C_DARK_GREY,
                          edgecolor=C_NEAR_BLACK, lw=2.0 * s, zorder=5)
        ax.add_patch(tire)
        # Hub
        hub = plt.Circle((wx, wheel_y), wheel_r * 0.45,
                         fill=True, facecolor=C_MED_GREY,
                         edgecolor=C_DARK_GREY, lw=1.0 * s, zorder=6)
        ax.add_patch(hub)
        # Axle
        axle = plt.Circle((wx, wheel_y), wheel_r * 0.08,
                          fill=True, facecolor=C_DARK_GREY,
                          edgecolor="none", zorder=7)
        ax.add_patch(axle)

    # Spoke lines
    for wx in [front_wx, rear_wx]:
        for angle in np.linspace(0, 2 * np.pi, 6, endpoint=False):
            ax.plot(
                [wx, wx + wheel_r * 0.4 * np.cos(angle)],
                [wheel_y, wheel_y + wheel_r * 0.4 * np.sin(angle)],
                color=C_DARK_GREY, lw=0.6 * s, zorder=6
            )

    # --- Frame / Body (main body polygon) ---
    body_pts = np.array([
        # Start from front axle area, go up along forks to headstock
        [front_wx + 0.10 * s, wheel_y + wheel_r * 0.3],
        [front_wx - 0.05 * s, cy + 0.35 * s],   # top of front fork / headstock
        # Fuel tank / rider area
        [cx - 0.30 * s, cy + 0.50 * s],          # tank front
        [cx - 0.05 * s, cy + 0.55 * s],          # tank peak
        [cx + 0.15 * s, cy + 0.48 * s],          # seat front
        [cx + 0.45 * s, cy + 0.35 * s],          # seat rear
        # Tail / rear cowl
        [rear_wx + 0.15 * s, cy + 0.10 * s],     # tail tip
        [rear_wx + 0.05 * s, cy - 0.05 * s],     # tail bottom
        # Swing arm / bottom
        [rear_wx, wheel_y + wheel_r * 0.3],
        [cx + 0.10 * s, cy - 0.25 * s],          # engine bottom
        [cx - 0.20 * s, cy - 0.20 * s],          # engine front bottom
    ])
    body = plt.Polygon(body_pts, closed=True,
                       facecolor=C_DARK_BLUE, edgecolor=C_NEAR_BLACK,
                       lw=1.5 * s, alpha=0.9, zorder=7)
    ax.add_patch(body)

    # --- Engine block (darker rectangle in lower center) ---
    eng_pts = np.array([
        [cx - 0.30 * s, cy - 0.20 * s],
        [cx - 0.30 * s, cy + 0.10 * s],
        [cx + 0.10 * s, cy + 0.10 * s],
        [cx + 0.10 * s, cy - 0.25 * s],
    ])
    eng = plt.Polygon(eng_pts, closed=True,
                      facecolor="#004A7C", edgecolor=C_NEAR_BLACK,
                      lw=1.0 * s, alpha=0.9, zorder=8)
    ax.add_patch(eng)

    # --- Front fork (two parallel lines) ---
    fork_top_x = front_wx - 0.02 * s
    fork_top_y = cy + 0.35 * s
    fork_bot_x = front_wx + 0.08 * s
    fork_bot_y = wheel_y + wheel_r * 0.15
    for offset in [-0.04 * s, 0.04 * s]:
        ax.plot(
            [fork_top_x + offset, fork_bot_x + offset],
            [fork_top_y, fork_bot_y],
            color=C_ORANGE, lw=2.0 * s, zorder=9, solid_capstyle="round"
        )

    # --- Rear swingarm ---
    ax.plot(
        [cx + 0.05 * s, rear_wx],
        [cy - 0.20 * s, wheel_y],
        color=C_DARK_GREY, lw=2.5 * s, zorder=8, solid_capstyle="round"
    )

    # --- Handlebar (short horizontal line at headstock) ---
    ax.plot(
        [front_wx - 0.15 * s, front_wx + 0.10 * s],
        [cy + 0.38 * s, cy + 0.38 * s],
        color=C_NEAR_BLACK, lw=2.0 * s, zorder=10, solid_capstyle="round"
    )

    # --- Exhaust pipe (rear bottom) ---
    exhaust_y = cy - 0.25 * s
    ax.plot(
        [cx + 0.10 * s, rear_wx - 0.05 * s, rear_wx + 0.05 * s],
        [exhaust_y, exhaust_y - 0.08 * s, exhaust_y - 0.05 * s],
        color=C_GREY, lw=2.5 * s, zorder=6, solid_capstyle="round"
    )

    # --- Windscreen (small triangle at front) ---
    ws_pts = np.array([
        [front_wx - 0.05 * s, cy + 0.35 * s],
        [front_wx - 0.15 * s, cy + 0.60 * s],
        [cx - 0.30 * s, cy + 0.50 * s],
    ])
    ws = plt.Polygon(ws_pts, closed=True,
                     facecolor=C_LIGHT_BLUE, edgecolor=C_DARK_BLUE,
                     lw=0.8 * s, alpha=0.5, zorder=9)
    ax.add_patch(ws)


# ==========================================================================
# SECTION TITLE (top banner)
# ==========================================================================
ax.text(5.0, 4.75, "Multi-Objective Hybrid Optimization for Racing Motorcycle Hybrid Powertrain",
        ha="center", va="center", fontsize=8.5, fontweight="bold",
        color=C_DARK_BLUE, fontfamily="serif", zorder=10)

# Thin horizontal rule under title
ax.plot([0.3, 9.7], [4.55, 4.55], color=C_DARK_BLUE, lw=1.0, zorder=5)

# ==========================================================================
# LEFT SECTION: Three-stage optimization pipeline
# ==========================================================================
left_x = 0.4
box_w = 2.4
box_h = 0.75

# Section label
ax.text(left_x + box_w / 2, 4.35, "Optimization Pipeline",
        ha="center", va="center", fontsize=8, fontweight="bold",
        color=C_NEAR_BLACK, fontfamily="serif")

# Stage 1: NSGA-II
y1 = 3.40
rounded_box(ax, left_x, y1, box_w, box_h,
            "NSGA-II\nGlobal Pareto Search",
            facecolor=C_DARK_BLUE, edgecolor=C_DARK_BLUE,
            fontsize=8.5, textcolor=C_WHITE)

# Arrow 1->2
arrow_down(ax, left_x + box_w / 2, y1 - 0.05, y1 - 0.35, color=C_DARK_BLUE)

# Stage 2: Bayesian Optimization
y2 = 2.20
rounded_box(ax, left_x, y2, box_w, box_h,
            "Bayesian Optimization\nLocal Refinement",
            facecolor=C_LIGHT_BLUE, edgecolor=C_DARK_BLUE,
            fontsize=8.5, textcolor=C_NEAR_BLACK)

# Arrow 2->3
arrow_down(ax, left_x + box_w / 2, y2 - 0.05, y2 - 0.35, color=C_DARK_BLUE)

# Stage 3: SAC (RL)
y3 = 1.00
rounded_box(ax, left_x, y3, box_w, box_h,
            "SAC Deep RL\nReal-Time Control",
            facecolor=C_TEAL, edgecolor="#006B5E",
            fontsize=8.5, textcolor=C_WHITE)

# Small label: "47-dim optimization space"
ax.text(left_x + box_w / 2, 0.55,
        "47-dimensional search space",
        ha="center", va="center", fontsize=6.5, fontstyle="italic",
        color=C_GREY, fontfamily="serif")

# ==========================================================================
# CENTER SECTION: Motorcycle + Hybrid Powertrain diagram
# ==========================================================================
cx = 5.0  # center x

ax.text(cx, 4.35, "Hybrid Powertrain",
        ha="center", va="center", fontsize=8, fontweight="bold",
        color=C_NEAR_BLACK, fontfamily="serif")

# Draw motorcycle
moto_cx = cx
moto_cy = 3.05
draw_motorcycle(ax, moto_cx, moto_cy, scale=1.0)

# --- Powertrain components (three small labelled boxes below motorcycle) ---
comp_y = 1.55
comp_w = 0.95
comp_h = 0.45

# ICE
ice_x = cx - 1.55
rounded_box(ax, ice_x, comp_y, comp_w, comp_h,
            "ICE",
            facecolor=C_VERMILLION, edgecolor="#B54A00",
            fontsize=8, textcolor=C_WHITE)

# Electric Motor
mot_x = cx - 0.475
rounded_box(ax, mot_x, comp_y, comp_w, comp_h,
            "Motor",
            facecolor=C_TEAL, edgecolor="#006B5E",
            fontsize=8, textcolor=C_WHITE)

# Battery
bat_x = cx + 0.6
rounded_box(ax, bat_x, comp_y, comp_w, comp_h,
            "Battery",
            facecolor=C_DARK_BLUE, edgecolor="#004A7C",
            fontsize=8, textcolor=C_WHITE)

# Connecting double-headed arrows between components
for x_start, x_end in [(ice_x + comp_w, mot_x), (mot_x + comp_w, bat_x)]:
    ax.annotate("", xy=(x_end, comp_y + comp_h / 2),
                xytext=(x_start, comp_y + comp_h / 2),
                arrowprops=dict(arrowstyle="<->", color=C_DARK_GREY, lw=1.2),
                zorder=6)

# Line from motorcycle to powertrain components
ax.plot([cx, cx], [moto_cy - 0.68, comp_y + comp_h + 0.08],
        color=C_DARK_GREY, lw=1.0, ls="--", zorder=3)

# Label: "Energy Flow Optimization"
ax.text(cx, 1.12, "Energy Flow Optimization",
        ha="center", va="center", fontsize=6.5, fontstyle="italic",
        color=C_GREY, fontfamily="serif")

# ==========================================================================
# ARROWS: Left pipeline --> Center motorcycle
# ==========================================================================
arrow_right(ax, left_x + box_w + 0.1, y2 + box_h / 2,
            moto_cx - 0.85 - 0.32 - 0.20, moto_cy + 0.1,
            color=C_DARK_BLUE, lw=2.0, connectionstyle="arc3,rad=-0.15")

# ==========================================================================
# ARROWS: Center motorcycle --> Right results
# ==========================================================================
arrow_right(ax, moto_cx + 0.85 + 0.32 + 0.20, moto_cy + 0.1,
            6.85, moto_cy + 0.1,
            color=C_TEAL, lw=2.0, connectionstyle="arc3,rad=-0.15")

# ==========================================================================
# RIGHT SECTION: Key results
# ==========================================================================
right_x = 7.0
res_w = 2.7
res_h = 0.55

ax.text(right_x + res_w / 2, 4.35, "Key Results",
        ha="center", va="center", fontsize=8, fontweight="bold",
        color=C_NEAR_BLACK, fontfamily="serif")

# Result boxes: place text offset to the right to leave room for icons
icon_x = right_x + 0.22
text_cx = right_x + res_w / 2 + 0.15  # shift text right

# Result 1: Lap time
r1_y = 3.55
rounded_box(ax, right_x, r1_y, res_w, res_h,
            "",  # empty -- text placed separately
            facecolor=C_WHITE, edgecolor=C_TEAL,
            fontsize=8.5, fontweight="bold", textcolor=C_TEAL,
            linewidth=2.0)
draw_down_triangle(ax, icon_x, r1_y + res_h / 2, size=0.09, color=C_TEAL)
ax.text(text_cx, r1_y + res_h / 2, "4.2% Lap Time Improvement",
        ha="center", va="center", fontsize=8.5, fontweight="bold",
        color=C_TEAL, fontfamily="serif", zorder=10)

# Result 2: Fuel reduction
r2_y = 2.80
rounded_box(ax, right_x, r2_y, res_w, res_h,
            "",
            facecolor=C_WHITE, edgecolor=C_DARK_BLUE,
            fontsize=8.5, fontweight="bold", textcolor=C_DARK_BLUE,
            linewidth=2.0)
draw_down_triangle(ax, icon_x, r2_y + res_h / 2, size=0.09, color=C_DARK_BLUE)
ax.text(text_cx, r2_y + res_h / 2, "12.8% Fuel Reduction",
        ha="center", va="center", fontsize=8.5, fontweight="bold",
        color=C_DARK_BLUE, fontfamily="serif", zorder=10)

# Result 3: FPGA inference
r3_y = 2.05
rounded_box(ax, right_x, r3_y, res_w, res_h,
            "",
            facecolor=C_WHITE, edgecolor=C_ORANGE,
            fontsize=8.5, fontweight="bold", textcolor="#B38600",
            linewidth=2.0)
draw_lightning(ax, icon_x, r3_y + res_h / 2, size=0.10, color=C_ORANGE)
ax.text(text_cx, r3_y + res_h / 2, "0.4 ms FPGA Inference",
        ha="center", va="center", fontsize=8.5, fontweight="bold",
        color="#B38600", fontfamily="serif", zorder=10)

# Result 4: Safety
r4_y = 1.30
rounded_box(ax, right_x, r4_y, res_w, res_h,
            "",
            facecolor=C_WHITE, edgecolor=C_VERMILLION,
            fontsize=8.5, fontweight="bold", textcolor=C_VERMILLION,
            linewidth=2.0)
draw_checkmark(ax, icon_x, r4_y + res_h / 2, size=0.09, color=C_VERMILLION)
ax.text(text_cx, r4_y + res_h / 2, "94% Fewer Wheelie Incidents",
        ha="center", va="center", fontsize=8.5, fontweight="bold",
        color=C_VERMILLION, fontfamily="serif", zorder=10)

# ==========================================================================
# Bottom credit line (very small)
# ==========================================================================
ax.text(5.0, 0.15,
        "NSGA-II + Bayesian Optimization + Soft Actor-Critic  |  Validated on Imperial College Battery Dataset + MotoStudent Telemetry",
        ha="center", va="center", fontsize=5.5, color=C_GREY,
        fontfamily="serif", fontstyle="italic")

# ==========================================================================
# Save
# ==========================================================================
out_dir = os.path.dirname(os.path.abspath(__file__))
fig_dir = os.path.join(out_dir, "figures")
os.makedirs(fig_dir, exist_ok=True)

out_path = os.path.join(fig_dir, "graphical_abstract.pdf")
fig.savefig(out_path, format="pdf", bbox_inches="tight",
            pad_inches=0.05, facecolor=C_WHITE)
print(f"Saved: {out_path}")

# Also save PNG for quick preview
out_png = os.path.join(fig_dir, "graphical_abstract.png")
fig.savefig(out_png, format="png", bbox_inches="tight",
            pad_inches=0.05, facecolor=C_WHITE, dpi=300)
print(f"Saved: {out_png}")

plt.close(fig)
print("Done.")
