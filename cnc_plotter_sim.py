"""
CNC XY Plotter Robot — Drawing Simulation
==========================================
Platform : Windows (Python + OpenCV + Matplotlib)
Robot    : CNC-style XY gantry plotter (like a pen plotter / drawing machine)

What it does:
  1. Opens a file picker → you select any image
  2. Canny edge detection extracts the sketch contours
  3. Simulates an XY plotter head moving across a canvas
  4. Draws strokes in real-time — visible ink accumulates on the canvas

Install:
  pip install opencv-python matplotlib numpy Pillow

Run:
  python cnc_plotter_sim.py
"""

import cv2
import numpy as np
import matplotlib
matplotlib.use("TkAgg")          # Windows-safe backend
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.lines   import Line2D
import matplotlib.animation as animation
import tkinter as tk
from tkinter import filedialog
import math, sys, os

# ── Plotter workspace (metres) ──────────────────────────────────────────────
CANVAS_W  = 0.30   # plotter travel X  (300 mm)
CANVAS_H  = 0.25   # plotter travel Y  (250 mm)
RAIL_XMIN = -0.02
RAIL_XMAX =  CANVAS_W + 0.02
RAIL_YMIN = -0.02
RAIL_YMAX =  CANVAS_H + 0.02

# ── Simulation speed ────────────────────────────────────────────────────────
DRAW_SPEED   = 80    # frames per second (target)
SKIP_POINTS  = 4     # sample every Nth contour point
MAX_PTS      = 3000  # max total drawing points


# ── Image → contour paths ────────────────────────────────────────────────────
def image_to_paths(image_path):
    img = cv2.imread(image_path)
    if img is None:
        raise ValueError(f"Cannot read: {image_path}")

    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

    # Downscale large images
    h, w = gray.shape
    if max(h, w) > 500:
        s = 500 / max(h, w)
        gray = cv2.resize(gray, (int(w*s), int(h*s)))
        h, w = gray.shape

    # Pre-process
    gray  = cv2.equalizeHist(gray)
    blur  = cv2.bilateralFilter(gray, 9, 75, 75)
    edges = cv2.Canny(blur, 40, 120)
    kern  = np.ones((2,2), np.uint8)
    edges = cv2.dilate(edges, kern, iterations=1)

    contours, _ = cv2.findContours(edges, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
    contours    = sorted(contours, key=cv2.contourArea, reverse=True)

    paths = []
    total = 0
    for cnt in contours:
        if cv2.contourArea(cnt) < 15:
            continue
        pts = cnt[::SKIP_POINTS, 0, :]   # (N,2): px_x, px_y
        if len(pts) < 2:
            continue
        seg = []
        for px, py in pts:
            # map pixel → plotter coords (m), flip Y
            rx = (px / w) * CANVAS_W
            ry = CANVAS_H - (py / h) * CANVAS_H
            seg.append((rx, ry))
        if len(seg) >= 2:
            paths.append(seg)
            total += len(seg)
        if total >= MAX_PTS:
            break

    return paths, cv2.cvtColor(img, cv2.COLOR_BGR2RGB), edges


# ── File picker ──────────────────────────────────────────────────────────────
def pick_image():
    root = tk.Tk(); root.withdraw()
    path = filedialog.askopenfilename(
        title="Select image for the plotter",
        filetypes=[("Images","*.png *.jpg *.jpeg *.bmp *.tiff"),("All","*.*")]
    )
    root.destroy()
    return path


# ── Build animation frame list ───────────────────────────────────────────────
def build_frames(paths):
    """
    Each frame = (x, y, pen_down)
    pen_down=False → travel move (no ink)
    pen_down=True  → draw move (ink)
    """
    frames = []
    for seg in paths:
        # lift pen, rapid-travel to segment start
        frames.append((seg[0][0], seg[0][1], False))
        for x, y in seg:
            frames.append((x, y, True))
    return frames


# ── Main ─────────────────────────────────────────────────────────────────────
def run(image_path=None):
    if image_path is None:
        print("Opening file picker…")
        image_path = pick_image()
    if not image_path:
        print("No file selected."); sys.exit(0)

    print(f"Processing  : {os.path.basename(image_path)}")
    paths, rgb_img, edges = image_to_paths(image_path)
    frames = build_frames(paths)
    total  = len(frames)
    print(f"Paths       : {len(paths)}")
    print(f"Total frames: {total}")
    print("Starting simulation…  (close the window to exit)")

    # ── Figure ───────────────────────────────────────────────────────────────
    fig = plt.figure(figsize=(17, 7), facecolor="#111418")
    fig.suptitle(
        "CNC XY Plotter Robot — Simulation",
        color="white", fontsize=15, fontweight="bold", y=0.97
    )

    ax_src  = fig.add_axes([0.01, 0.08, 0.28, 0.82])   # input image
    ax_edge = fig.add_axes([0.31, 0.08, 0.28, 0.82])   # edge map
    ax_plt  = fig.add_axes([0.62, 0.08, 0.36, 0.82])   # plotter

    for ax in (ax_src, ax_edge, ax_plt):
        ax.set_facecolor("#1b1f27")
        for sp in ax.spines.values():
            sp.set_color("#444")

    # Source & edge panels
    ax_src.imshow(rgb_img);  ax_src.axis("off")
    ax_src.set_title("Input Image", color="white", fontsize=11, pad=6)

    ax_edge.imshow(edges, cmap="gray"); ax_edge.axis("off")
    ax_edge.set_title("Edge Detection (Canny)", color="white", fontsize=11, pad=6)

    # ── Plotter panel ─────────────────────────────────────────────────────────
    pad = 0.03
    ax_plt.set_xlim(RAIL_XMIN - pad, RAIL_XMAX + pad)
    ax_plt.set_ylim(RAIL_YMIN - pad, RAIL_YMAX + pad)
    ax_plt.set_aspect("equal")
    ax_plt.set_title("CNC Plotter — Live Drawing", color="white", fontsize=11, pad=6)
    ax_plt.tick_params(colors="#666", labelsize=8)
    ax_plt.set_xlabel("X  (m)", color="#888", fontsize=9)
    ax_plt.set_ylabel("Y  (m)", color="#888", fontsize=9)

    # Paper / canvas
    paper = mpatches.FancyBboxPatch(
        (0, 0), CANVAS_W, CANVAS_H,
        boxstyle="square,pad=0",
        linewidth=2, edgecolor="#4fc3f7",
        facecolor="#f5f0e8",   # warm white — like real paper
        zorder=1
    )
    ax_plt.add_patch(paper)

    # X-rail (horizontal bar at current Y)
    x_rail, = ax_plt.plot(
        [RAIL_XMIN, RAIL_XMAX], [CANVAS_H/2, CANVAS_H/2],
        "-", color="#546e7a", lw=6, zorder=2, solid_capstyle="round"
    )
    # Y-rail (vertical track, fixed)
    ax_plt.plot(
        [RAIL_XMAX+0.01, RAIL_XMAX+0.01], [RAIL_YMIN, RAIL_YMAX],
        "-", color="#37474f", lw=8, zorder=2, solid_capstyle="round"
    )
    ax_plt.plot(
        [RAIL_XMIN-0.01, RAIL_XMIN-0.01], [RAIL_YMIN, RAIL_YMAX],
        "-", color="#37474f", lw=8, zorder=2, solid_capstyle="round"
    )

    # Plotter carriage (the moving head)
    carriage_body, = ax_plt.plot([], [], "s", color="#ff9800",
                                  ms=14, zorder=6, markeredgecolor="#e65100",
                                  markeredgewidth=1.5)
    pen_dot,       = ax_plt.plot([], [], "o", color="#e53935",
                                  ms=5,  zorder=7)
    # Pen-down indicator line (tiny vertical "pen")
    pen_line,      = ax_plt.plot([], [], "-", color="#333", lw=2, zorder=7)

    # ── Drawn ink ── we use a LineCollection-style approach:
    # All completed strokes stored as separate Line2D objects on ax_plt
    # Active (current) stroke is a separate accumulating line
    active_line,   = ax_plt.plot([], [], "-",
                                  color="#1a237e",   # dark blue ink
                                  lw=1.4,
                                  alpha=0.92,
                                  zorder=5)

    completed_lines = []   # store finished strokes

    # State
    cur_stroke_x = []
    cur_stroke_y = []

    # HUD labels
    status_lbl = ax_plt.text(
        0.01, -0.018, "Initialising",
        color="#aaa", fontsize=9, transform=ax_plt.transData, zorder=8
    )
    pct_lbl = ax_plt.text(
        CANVAS_W - 0.005, -0.018, "0 %",
        color="#aaa", fontsize=9, ha="right",
        transform=ax_plt.transData, zorder=8
    )
    seg_lbl = ax_plt.text(
        CANVAS_W/2, CANVAS_H + 0.012, "",
        color="#4fc3f7", fontsize=8, ha="center",
        transform=ax_plt.transData, zorder=8
    )

    # Legend
    legend_elems = [
        Line2D([0],[0], color="#ff9800",  lw=0, marker="s", ms=8, label="Plotter head"),
        Line2D([0],[0], color="#546e7a",  lw=3,              label="X rail"),
        Line2D([0],[0], color="#1a237e",  lw=1.5,            label="Drawn ink"),
        Line2D([0],[0], color="#e53935",  lw=0, marker="o", ms=5, label="Pen tip"),
    ]
    ax_plt.legend(handles=legend_elems, loc="upper left",
                  fontsize=8, facecolor="#1b1f27",
                  edgecolor="#444", labelcolor="white")

    # ── Animation update ─────────────────────────────────────────────────────
    def update(fi):
        nonlocal cur_stroke_x, cur_stroke_y

        if fi >= len(frames):
            return []

        x, y, pen_down = frames[fi]

        # Move X-rail to current Y position
        x_rail.set_ydata([y, y])

        # Move carriage to (x, y)
        carriage_body.set_data([x], [y])
        pen_dot.set_data([x], [y])

        # Pen visual: short line down from carriage
        pen_len = 0.012 if pen_down else 0.004
        pen_line.set_data([x, x], [y, y - pen_len])
        pen_line.set_color("#222" if pen_down else "#888")

        # Ink accumulation
        if pen_down:
            cur_stroke_x.append(x)
            cur_stroke_y.append(y)
            active_line.set_data(cur_stroke_x, cur_stroke_y)
            active_line.set_color("#1a237e")
        else:
            # Pen lifted → freeze current stroke as a permanent line
            if len(cur_stroke_x) > 1:
                ln, = ax_plt.plot(
                    cur_stroke_x, cur_stroke_y,
                    "-", color="#1a237e", lw=1.4, alpha=0.92, zorder=5
                )
                completed_lines.append(ln)
            # Reset active stroke
            cur_stroke_x = []
            cur_stroke_y = []
            active_line.set_data([], [])

        pct = int(100 * fi / max(total - 1, 1))
        if pen_down:
            status_lbl.set_text("✎  Pen DOWN — drawing")
            status_lbl.set_color("#69f0ae")
        else:
            status_lbl.set_text("↗  Pen UP  — moving")
            status_lbl.set_color("#ff9800")

        pct_lbl.set_text(f"{pct} %")
        seg_lbl.set_text(f"Segment {sum(1 for f in frames[:fi] if not f[2])} / {len(paths)}")

        return [x_rail, carriage_body, pen_dot, pen_line,
                active_line, status_lbl, pct_lbl, seg_lbl]

    ani = animation.FuncAnimation(
        fig, update,
        frames=total,
        interval=max(1, 1000 // DRAW_SPEED),
        blit=False,
        repeat=False
    )

    plt.show()
    print("Simulation complete.")


if __name__ == "__main__":
    run(sys.argv[1] if len(sys.argv) > 1 else None)
