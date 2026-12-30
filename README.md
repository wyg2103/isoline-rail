# Isoline Rail

Practice score 51.3 across five cities, with all 15 service tests passed.<br>
The solver connects population peaks, then moves junctions and reshapes routes to reach more people with less track. It compares layouts under several assumptions about which peaks have stations and adds short branches where coverage looks fragile.<br>
Sharing junctions and adjusting track geometry saved the most track in an early comparison, cutting 97.9 km across the five practice cities.<br>
The solver may miss the coverage target if suburban trains reach more people near the edge of the map than the population pattern suggests.

## Reproduce the score

Use the [official kit](https://github.com/LordSecretive/beat-the-slime-mould/tree/867823f0b931eba8429a84e243f0974560872afa) with Python 3.12, the kit requirements and Numba 0.61.2. From the kit directory, run `python score.py --run /path/to/entry.py`. The solver uses only the population cells and peaks in the input. It runs offline with fixed seeds and iteration counts.
