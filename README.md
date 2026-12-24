# Isoline Rail

Practice score 51.9 across five cities, with all 15 service tests passed.<br>
The solver uses simulated annealing to connect population peaks with short, resilient routes. It moves junctions, grows feeders to reach more residents and adds links where they most reduce detours.<br>
Sharing junctions and adjusting track geometry saved 97.9 km across the five practice cities in a matched comparison.<br>
A city with unusually extensive suburban rail may need more coverage or redundancy than its population pattern suggests.

## Practice results

Each pair shows the proposed railway first and the real railway second. Coverage must be higher, detour lower and the share of track vulnerable to a break smaller. A failure on any one measure means a score of 150 for that city.

| City | Score | Track (km) | Within 1 km (%) | Mean detour | Cut off (%) |
| --- | ---: | ---: | ---: | ---: | ---: |
| Berlin | 34.2 | 315.7 / 922.2 | 67.86 / 64.20 | 1.3551 / 1.4985 | 1.89 / 3.52 |
| Madrid | 51.1 | 362.9 / 710.4 | 75.00 / 73.40 | 1.3986 / 1.4535 | 2.94 / 12.81 |
| Seoul | 45.1 | 496.4 / 1100.8 | 74.10 / 72.45 | 1.3592 / 1.4220 | 0.00 / 4.79 |
| Vienna | 50.5 | 307.6 / 608.6 | 70.90 / 67.99 | 1.4582 / 1.5957 | 17.86 / 27.13 |
| Warsaw | 78.6 | 331.1 / 421.1 | 67.47 / 50.92 | 1.3669 / 1.5856 | 18.57 / 38.53 |

The official scorer gives each city equal weight. The slime mould scored 129.5 on the same inputs. The organizer will determine the ranking on five unseen cities.

## How the search works

1. Estimate coverage, detour and bridge exposure from the shape and concentration of the population. Heavy demand along one edge of the map can indicate a larger urban area beyond it. The solver has no station list or reference scores, so it connects every peak.
2. Add nearby links to a spanning tree. Run 30 simulated annealing searches with fixed seeds and 120,000 steps each. Some moves change up to three links at once to move a stop between routes. Update overlapping catchments incrementally and evaluate shortest paths and bridges on the graph of peaks.
3. Allow lines to share Y junctions and grow feeder branches to reach more residents. A primal-dual iteration shortens track by moving junctions and sliding contact points inside disks of radius 0.9965 km around the cells they serve. Peaks stay fixed.
4. Refine the four most promising networks. Prune expensive branches, replace bends with chords and rebuild any missing coverage. Compare the complete routes with both uniform and population-rank weights. Add up to three short links where they save enough detour per kilometre.
5. Trim the most expensive stretches. A chord can replace a bend and a branch with no peak can be removed. Allow up to one percentage point below the estimated coverage target if track saved per resident exceeds the network average by at least 20%. Bound the increase in bridge exposure to 0.3 percentage points.

With junction sharing and geometric relaxation disabled, the same search and seeds used 1,911.6 km and scored 54.7. With both enabled the network used 1,813.7 km and scored 51.9. Both runs passed all 15 practice tests. A short reference railway can still give a high relative score even if the proposal passes all three tests.

## Reproduce the score

Use Python 3.12 and the [official kit at the tested revision](https://github.com/LordSecretive/beat-the-slime-mould/tree/867823f0b931eba8429a84e243f0974560872afa). Put the kit in a sibling directory named `beat-the-slime-mould`. Run these commands in a fresh virtual environment from the directory containing `entry.py`.

```sh
python -m pip install -r ../beat-the-slime-mould/requirements.txt numba==0.61.2
python ../beat-the-slime-mould/score.py --run ../beat-the-slime-mould/blob.py --out baseline
python ../beat-the-slime-mould/score.py --run entry.py --out out
```

The last command generates `out/score.json` and `out/preview.png`. To process a single stripped input, use `python entry.py city.json network.json`. The solver reads only `people` and `peaks`, uses fixed seeds and iteration counts, and runs offline.

## Credits

The kit uses WorldPop 2020 population data (1 km, UN-adjusted, CC BY 4.0), railway data © OpenStreetMap contributors (1 December 2026, ODbL), and the Jost typeface (SIL Open Font License) for its poster.
