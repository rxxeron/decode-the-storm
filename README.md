# Team Parasites: Decode the Storm

Our drone delivery controller for the Decode December final round. Team code: `DD-2026-6646CB5F`.

Every map has more orders than the fleet can deliver, so the bot keeps asking one question: **what should each drone do next?**

The whole controller is one file: [`DD-2026-6646CB5F.py`](DD-2026-6646CB5F.py).

## Results

| Public map | Starter bot | Our bot |
|---|---:|---:|
| Valley Ops | 201 | **695** |
| Gale Corridor | 177 | **686** |
| Cold Chain Surge | 216 | **691** |
| Frontier Relay | 100 | **657** |
| **Average** | 174 | **682** |

- The starter bot loses 36 of its 37 drones on these maps. Ours loses none.
- On 96 new maps we generated ourselves, it averages **674** with no crashes.

## How it works

The bot runs this loop on every tick:

1. **Look:** read the new orders, wind, storms, no-fly zones and hub power.
2. **Plan:** greedy insertion gives orders to the drones where they earn the most, using quick estimates.
3. **Improve:** a large neighbourhood search takes out a few related orders, rebuilds those routes, and keeps the change only if the plan gets better.
4. **Check:** before a drone moves, the bot works out that flight exactly, including the battery it needs to reach a hub.

A few more choices:

- **Every trip has a price.** It's worth the points it earns, minus the drone time and battery it uses.
- **Routes bend around danger.** Drones follow the edge of a storm or no-fly zone, using where a storm will be when they get there.
- **Mixed fleet.** The target is about 30% of the budget on Scouts, 40% on Runners and 30% on Heavies, plus one more drone when it fits.

## What we tested

| Change | Tested on | Result | Decision |
|---|---|---|---|
| One more drone on tight budgets | 144 maps | 603 to 626 | Kept |
| Deeper search, closer drop and dock edges | 96 new maps | 671 to 674 | Kept |
| Check hub power before a recon scan | Cold Chain Surge | 682 to 691 | Kept |
| Move idle drones towards demand | 312 maps | 2 to 3 points lost | Left out |
| More Runners, fewer Scouts | our own maps | 3 to 4 points lost | Left out |
| Hand orders over between hubs | our own maps | almost no change | Left out |

## What we'd still fix

- Long-distance maps are our weakest type.
- The bot aims for the same mix of drones on every map, because it can't see the orders when it buys them.
- Some heavy Critical orders are lost when no Heavy is close enough.

## Run it

You need Python 3.9 or newer. On macOS or Linux, use `python3` instead of `py`.

```bash
# Official checks and scores on all four public maps
py run.py --bot DD-2026-6646CB5F.py --check --all

# Watch one map in the replay viewer
py run.py --bot DD-2026-6646CB5F.py --scenario pub_02_gale_corridor --view
```

## About the challenge

The engine, viewer, public maps and starter bot come from the organizers. Their original README is in [`docs/PARTICIPANT_GUIDE.md`](docs/PARTICIPANT_GUIDE.md), next to the [rules and scoring](docs/RULES_AND_SCORING.md) and the [API reference](docs/API_REFERENCE.md).

## Team and AI use

Team Parasites: [rxxeron](https://github.com/rxxeron), [mazev-erse](https://github.com/mazev-erse) and [NasehAreeb-web](https://github.com/NasehAreeb-web).

We used Claude Code, an AI coding assistant, to write and test the controller. We set the goals and made the final decisions.
