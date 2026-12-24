# Isoline Rail

Practice score 51.4 across five cities, with all 15 service tests passed.<br>
Simulated annealing connects population peaks and moves junctions so routes can share track. The solver varies the population map and tests possible sets of served peaks before it accepts shorter routes.<br>
Sharing junctions and adjusting track geometry saved 97.9 km across the five practice cities in a matched test of the initial search.<br>
An extensive suburban railway may reach more residents than the population map suggests, especially near the edge of the city.

## Practice results

Each pair shows the proposed railway first and the real railway second. Coverage must be higher, detour lower and the share of track vulnerable to a break smaller. A failure on any one measure means a score of 150 for that city.

| City | Score | Track (km) | Within 1 km (%) | Mean detour | Cut off (%) |
| --- | ---: | ---: | ---: | ---: | ---: |
| Berlin | 33.6 | 310.3 / 922.2 | 67.28 / 64.20 | 1.3531 / 1.4985 | 1.90 / 3.52 |
| Madrid | 50.5 | 358.8 / 710.4 | 74.60 / 73.40 | 1.3893 / 1.4535 | 3.18 / 12.81 |
| Seoul | 44.5 | 489.9 / 1100.8 | 74.10 / 72.45 | 1.3669 / 1.4220 | 0.00 / 4.79 |
| Vienna | 50.3 | 306.1 / 608.6 | 70.19 / 67.99 | 1.4474 / 1.5957 | 17.28 / 27.13 |
| Warsaw | 78.2 | 329.1 / 421.1 | 66.77 / 50.92 | 1.3653 / 1.5856 | 18.06 / 38.53 |

The official scorer gives each city equal weight. The slime mould scored 129.5 on the same inputs. The organizer will determine the ranking on five unseen cities.

## How the search works

1. Estimate coverage, detour and bridge exposure from the shape and concentration of the population. Heavy demand along one edge of the map can indicate a larger urban area beyond it. The solver has no station list or reference scores, so it connects every peak.
2. Add nearby links to a spanning tree. Run 30 simulated annealing searches with fixed seeds and 120,000 steps each. Some moves change up to three links at once to move a stop between routes. Update overlapping catchments incrementally and evaluate shortest paths and bridges on the graph of peaks.
3. Allow lines to share Y junctions and grow feeder branches to reach more residents. A primal-dual iteration shortens track by moving junctions and sliding contact points inside disks of radius 0.9965 km around the cells they serve. Peaks stay fixed.
4. Refine the four most promising networks. Prune expensive branches, replace bends with chords and rebuild any missing coverage. Compare the complete routes with both uniform and population-rank weights. Add up to three short links where they save enough detour per kilometre.
5. Trim the most expensive stretches. A chord can replace a bend and a branch with no peak can be removed. Allow up to one percentage point below the estimated coverage target if track saved per resident exceeds the network average by at least 20%. Bound the increase in bridge exposure to 0.3 percentage points.
6. Perturb the population up to ten times and estimate coverage again. This can raise the target by up to 0.8 percentage points or lower it by up to 1.5 points. Give busy links a higher cost when moving junctions, exchange whole sections of track and check detours for 68 possible sets of counted peaks. Group bridges by the peaks each break would separate to limit the extra exposure for any subset.

## What saved track

In a matched test of the initial search, disabling junction sharing and geometric relaxation produced 1,911.6 km of track and a score of 54.7. With both enabled, it used 1,813.7 km and scored 51.9. The final refinement in step 6 reduced the total by a further 19.5 km to 1,794.2 km. All three runs passed the 15 practice tests. Lengths are sums of the city values shown by the scorer.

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
