# Isoline Rail

Practice score 53.5 across five cities, with all 15 service tests passed.<br>
The solver anneals links between population peaks to balance reach, detour and resilience. It grows feeders and slides junctions and track inside one-kilometre catchments to shorten the network.<br>
Sharing junctions and relaxing track geometry saved 96.0 km across the five cities in a matched comparison.<br>
A dispersed city with unusually extensive suburban rail can exceed the predicted reach and resilience targets.

## Practice results

The official scorer compares the proposed railway with the real one in each city. Each pair below gives the proposed value first. Higher coverage, lower detour and a smaller share of vulnerable track must all hold in the same city.

| City | Score | Track (km) | Within 1 km (%) | Mean detour | Cut off (%) |
| --- | ---: | ---: | ---: | ---: | ---: |
| Berlin | 35.1 | 324.0 / 922.2 | 67.97 / 64.20 | 1.3630 / 1.4985 | 1.89 / 3.52 |
| Madrid | 51.5 | 365.7 / 710.4 | 75.07 / 73.40 | 1.3969 / 1.4535 | 3.15 / 12.81 |
| Seoul | 47.6 | 524.4 / 1100.8 | 76.74 / 72.45 | 1.3749 / 1.4220 | 0.28 / 4.79 |
| Vienna | 51.7 | 314.5 / 608.6 | 70.94 / 67.99 | 1.4483 / 1.5957 | 14.22 / 27.13 |
| Warsaw | 81.8 | 344.6 / 421.1 | 67.47 / 50.92 | 1.3771 / 1.5856 | 17.98 / 38.53 |

The score averages the five city scores with equal weights. The official slime mould scored 129.5 on the same inputs. Only the organizer's run on five unseen cities determines the ranking.

## How the search works

1. Estimate service targets from the population footprint, concentration near peaks, and the position and shape of the settlement. The solver has no station list or reference scores. It connects every peak.
2. Start from a spanning tree augmented with nearby links. Use ten seeded runs of 120,000 proposals to change the topology. Track overlapping catchments incrementally and evaluate shortest paths and bridges on the peak graph.
3. Split sharp junctions and add feeders where each kilometre can reach the most new residents. Insert movable contact points for served cells. A primal-dual iteration shortens track while projecting those contacts into disks of radius 0.9965 km. Peaks remain fixed.
4. Remove costly branches and release selected contacts, then rebuild coverage. Compare candidates using length, detour and bridge exposure. The real station mask remains unknown, so these last two estimates use all peaks.

With junction sharing and geometric relaxation disabled, the same seeded search used 1,969.2 km and scored 56.2. The complete method used 1,873.2 km and scored 53.5. Both versions passed all five practice cities. Population alone cannot reveal how extensively a city has built railways, and an unusually short real railway can also make a valid design expensive in relative terms.

## Reproduce the score

Use Python 3.12 and the [official kit at the tested revision](https://github.com/LordSecretive/beat-the-slime-mould/tree/867823f0b931eba8429a84e243f0974560872afa). With the kit in a sibling directory named `beat-the-slime-mould`, run these commands from the directory containing `entry.py` in a fresh virtual environment.

```sh
python -m pip install -r ../beat-the-slime-mould/requirements.txt numba==0.61.2
python ../beat-the-slime-mould/score.py --run ../beat-the-slime-mould/blob.py --out baseline
python ../beat-the-slime-mould/score.py --run entry.py --out out
```

The last command produces `out/score.json` and `out/preview.png`. To process one stripped input, run `python entry.py city.json network.json`. The program reads only `people` and `peaks`, uses fixed seeds and iteration counts, and needs no network connection.

## Credits

The competition kit uses WorldPop 2020 population data (1 km, UN-adjusted, CC BY 4.0), railway data © OpenStreetMap contributors (1 December 2026, ODbL), and the Jost typeface (SIL Open Font License) for the poster.
