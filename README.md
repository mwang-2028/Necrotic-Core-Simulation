# Necrotic Core Simulation

This is a 2D agent-based model of a tumor spheroid. It starts from one cancer cell and grows to 5000 cells. Each cell is a circle that grows, divides, and gets pushed around by its neighbors. The cells eat nutrient from a grid, and the nutrient spreads by diffusion. Cells in the middle run out of nutrient and die, so the spheroid ends up with a dead (necrotic) core and a living rim around it.

## How to run it

I use Anaconda on a Mac. In the folder with the code:

```
pip install -r requirements.txt
python spheroid.py
```

One run takes about 2 to 3 minutes. It prints the cell count every 24 hours, saves the results, and then opens the plots. Close the plot windows to finish.

## What the model does

Each time step (0.01 hours):

1. **Grow:** every living cell grows from radius R0 = 5 um up to sqrt(2) x R0, which doubles its area. With full nutrient this takes about 18 hours, and each cell gets a random growth speed (up to 25% faster or slower) so they don't all divide at once. The growth speed is multiplied by the nutrient level around the cell (1 = fresh medium), so a cell with half the nutrient grows half as fast.
2. **Divide:** when a cell reaches full size it splits into two cells of radius R0, but only if the nutrient around it is at least 0.2. Otherwise it waits at full size. One daughter stays where the mother was and the other goes 1.5 x R0 away in a random direction.
3. **Push:** cells that overlap push each other apart with a force K / d (d = distance between centers). Friction slows them down, and the motion comes from F = ma.
4. **Eat:** each living cell eats from the grid points under it and right around it. If cells share a point they split it, so the grid can't go below 0.
5. **Diffuse:** once every hour the nutrient spreads out with du/dt = D times the Laplacian of u. I use a 5-point stencil and backward Euler. The edge of the box is held at the fresh medium level (1), like a big dish of medium around the spheroid. Grid points inside cells are blocked, so nutrient only moves through the gaps.
6. **Die:** a cell starves if the average nutrient around it drops below 0.2. It dies after a random time (about 12 hours). Dead cells stay in place and still take up space.

The run stops at 5000 cells, or earlier if any cell touches the edge of the box, because after that the wall would change the shape of the spheroid.

## Outputs

These are saved in the same folder:

- `results.csv`: numbers every hour (cell count, living, dead, spheroid radius, necrotic core radius, rim width, average speed)
- `tracked_variables.png`: those numbers plotted over time
- `snapshot.png`: the spheroid at the end next to the nutrient map
- `summary.png`: the spheroid at the end with each living cell colored by the nutrient around it, the nutrient map with contour lines, and a centre-to-edge profile of living cells and nutrient
- `over_time.png`: the spheroid at a few cell counts
- `growth.gif`: animation of the whole run

## Main parameters

They're all at the top of `spheroid.py`.

| Name | Value | What it is |
|---|---|---|
| `R0` | 5 um | radius of a new cell |
| `DAUGHTER_DISTANCE` | 1.5 | how far apart new daughter cells are placed (in R0) |
| `K_COLLISION` | 6000 | strength of the push between cells (smallest K where the overlap stops going down in the K sweep) |
| `FRICTION` | 20 | friction that slows cells down |
| `BOX` | 1200 um | size of the square box |
| `FRESH_EDGE` | True | edge of the box is fresh medium (False = closed edge) |
| `GRID_SPACING` | 5 um | spacing of the nutrient grid |
| `CONSUMPTION` | 0.02 per hour | how fast a cell eats (1 = starting amount on a grid point) |
| `STARVE_THRESHOLD` | 0.2 | nutrient level where a cell starts to starve |
| `DIVIDE_THRESHOLD` | 0.2 | nutrient a cell needs to divide |
| `NUTRIENT_DIFFUSION` | 600 um^2/s | glucose diffusion in water |
| `CELL_PERMEABILITY` | 0 | how much nutrient gets through cells (0 = fully blocked) |
| `T_DEAD`, `T_DEAD_SD` | 12 h, 3 h | average and spread of the time a starving cell takes to die |
| `DT` | 0.01 h | time step |
| `TARGET_CELLS` | 5000 | the run stops at this many cells |
| `SEED` | 1 | random seed, so a run can be repeated exactly (change it to get a different run) |

## References

- Sutherland RM. Cell and environment interactions in tumor microregions: the multicell spheroid model. Science 240, 177-184 (1988).
- Casciari JJ, Sotirchos SV, Sutherland RM. Glucose diffusivity in multicellular tumor spheroids. Cancer Research 48, 3905-3909 (1988).
- Nicholson C, Syková E. Extracellular space structure revealed by diffusion analysis. Trends in Neurosciences 21, 207-215 (1998).
- Casciari JJ, Sotirchos SV, Sutherland RM. Variations in tumor cell growth rates and metabolism with oxygen concentration, glucose concentration, and extracellular pH. Journal of Cellular Physiology 151, 386-394 (1992).
- Ghaffarizadeh A, Heiland R, Friedman SH, Mumenthaler SM, Macklin P. PhysiCell: an open source physics-based cell simulator for 3-D multicellular systems. PLoS Computational Biology 14, e1005991 (2018).
- Jagiella N, Müller B, Müller M, Vignon-Clementel IE, Drasdo D. Inferring growth control mechanisms in growing multi-cellular spheroids of NSCLC cells from spatial-temporal image data. PLoS Computational Biology 12, e1004412 (2016).
- Angelini TE, Hannezo E, Trepat X, Marquez M, Fredberg JJ, Weitz DA. Glass-like dynamics of collective cell migration. PNAS 108, 4714-4719 (2011).
- BioNumbers BNID 104089, diffusion coefficient of glucose in water: https://bionumbers.hms.harvard.edu/bionumber.aspx?id=104089
