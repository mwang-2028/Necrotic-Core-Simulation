# Necrotic Core Simulation

This is a 2D agent-based model of a tumor spheroid. It starts from one cancer cell and grows to 5000 cells. Each cell is a circle that grows, divides, and gets pushed around by its neighbors. The cells eat nutrient from a grid, and the nutrient spreads by diffusion. Cells in the middle run out of nutrient and die, so the spheroid ends up with a dead (necrotic) core and a living rim around it.

## How to run it

I use Anaconda on a Mac. In the folder with the code:

```
pip install -r requirements.txt
python spheroid.py
```

One run takes about 2 minutes. It prints the cell count every 24 hours, saves the results, and then opens the plots. Close the plot windows to finish.

## What the model does

Each time step (0.01 hours):

1. **Grow:** every living cell grows from radius R0 = 5 um up to sqrt(2) x R0, which doubles its area. This takes about 18 hours, and each cell gets a random growth speed (up to 25% faster or slower) so they don't all divide at once.
2. **Divide:** when a cell reaches full size it splits into two cells of radius R0. One stays where the mother was and the other goes 1.5 x R0 away in a random direction.
3. **Push:** cells that overlap push each other apart with a force K / d (d = distance between centers). Friction slows them down, and the motion comes from F = ma.
4. **Eat:** each living cell eats from the grid points under it and right around it. If cells share a point they split it, so the grid can't go below 0.
5. **Diffuse:** once every hour the nutrient spreads out with du/dt = D times the Laplacian of u. I use a 5-point stencil and backward Euler. The edges of the box don't let nutrient in or out. Grid points inside cells are blocked, so nutrient only moves through the gaps.
6. **Die:** a cell starves if the average nutrient around it drops below 0.2. It dies after a random time (about 12 hours). Dead cells stay in place and still take up space.

## Outputs

These are saved in the same folder:

- `results.csv`: numbers every hour (cell count, living, dead, spheroid radius, necrotic core radius, rim width, average speed)
- `tracked_variables.png`: those numbers plotted over time
- `snapshot.png`: the spheroid at the end next to the nutrient map
- `over_time.png`: the spheroid at a few cell counts
- `growth.gif`: animation of the whole run

## Main parameters

They're all at the top of `spheroid.py`.

| Name | Value | What it is |
|---|---|---|
| `R0` | 5 um | radius of a new cell |
| `DAUGHTER_DISTANCE` | 1.5 | how far apart new daughter cells are placed (in R0) |
| `K_COLLISION` | 3200 | strength of the push between cells (picked from a sweep of K values) |
| `FRICTION` | 20 | friction that slows cells down |
| `BOX` | 1200 um | size of the square box |
| `GRID_SPACING` | 5 um | spacing of the nutrient grid |
| `CONSUMPTION` | 0.02 per hour | how fast a cell eats (1 = starting amount on a grid point) |
| `STARVE_THRESHOLD` | 0.2 | nutrient level where a cell starts to starve |
| `NUTRIENT_DIFFUSION` | 600 um^2/s | glucose diffusion in water |
| `CELL_PERMEABILITY` | 0 | how much nutrient gets through cells (0 = fully blocked) |
| `T_DEAD`, `T_DEAD_SD` | 12 h, 3 h | average and spread of the time a starving cell takes to die |
| `DT` | 0.01 h | time step |
| `TARGET_CELLS` | 5000 | the run stops at this many cells |

## References

- Sutherland RM. Cell and environment interactions in tumor microregions: the multicell spheroid model. Science 240, 177-184 (1988).
- Casciari JJ, Sotirchos SV, Sutherland RM. Glucose diffusivity in multicellular tumor spheroids. Cancer Research 48, 3905-3909 (1988).
- Nicholson C, Syková E. Extracellular space structure revealed by diffusion analysis. Trends in Neurosciences 21, 207-215 (1998).
- BioNumbers BNID 104089, diffusion coefficient of glucose in water: https://bionumbers.hms.harvard.edu/bionumber.aspx?id=104089
