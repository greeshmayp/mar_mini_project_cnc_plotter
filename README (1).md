# CNC XY Plotter Robot — Simulation (v2)

## What Changed from v1
- Robot model switched to **CNC XY gantry plotter** (like image 2 — X/Y rail system)
- **Visible ink** — dark blue strokes accumulate on a warm-white paper canvas
- Paper background renders like a real sheet of paper
- Moving **X-rail bar** tracks the carriage Y position
- Orange **plotter head** (carriage) moves along the rail
- Pen-down / pen-up indicator shows when drawing vs travelling

## Setup (Windows)
```
pip install opencv-python matplotlib numpy Pillow
```

## Run
```
python cnc_plotter_sim.py
```

A file picker opens. Select any JPG/PNG image.

## Tuning
Edit these values at the top of the script:

| Parameter     | Default | Effect                                 |
|---------------|---------|----------------------------------------|
| `DRAW_SPEED`  | 80      | Frames/sec — higher = faster animation |
| `SKIP_POINTS` | 4       | Lower = more detail (slower)           |
| `MAX_PTS`     | 3000    | Cap total points for speed             |
| `CANVAS_W/H`  | 0.30/0.25 | Plotter travel area in metres        |
