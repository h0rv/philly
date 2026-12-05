# Methodology and reproducibility

[Read the story](https://philly.horv.co/explorations/who-owns-philly/) or go straight to its [source notes and downloads](https://philly.horv.co/explorations/who-owns-philly/#methodology). The [neighborhood and census tract maps](https://philly.horv.co/explorations/who-owns-philly/#neighborhood-maps) appear alongside the reporting.

| Question | Records and decisions |
| --- | --- |
| Who holds the property value? | [Private holdings, address counts and assessed value](PUBLIC_SOURCES.md#private-holdings-and-assessed-value) |
| Who buys homes, and who lends? | [Purchase dates and prices](https://philly.horv.co/explorations/who-owns-philly/money-in-motion/sources/MOTION_COMPARISON.md), [resale prices before costs](https://philly.horv.co/explorations/who-owns-philly/money-in-motion/sources/MOTION_FLIPS.md), [mailing evidence](PUBLIC_SOURCES.md#mail-and-neighborhood-estimates), [recorded mortgage assignments](https://philly.horv.co/explorations/who-owns-philly/capital-pipelines/sources/UMBRELLA_ASSIGNMENTS.md) |
| What happened on the properties? | [Repeat complaints and citations](PUBLIC_SOURCES.md#complaints-and-inspections), [Homestead matches and Turn the Key sales](PUBLIC_SOURCES.md#housing-tax-breaks-and-public-land-sales), [conditions after resale](https://philly.horv.co/explorations/who-owns-philly/money-in-motion/sources/REVIEW_RESALES.md) |
| What ownership records are missing? | [What a rental license discloses](https://philly.horv.co/explorations/who-owns-philly/capital-pipelines/sources/UMBRELLA_LICENSES.md), [state company filings (aggregate-only public extract)](https://philly.horv.co/explorations/who-owns-philly/capital-pipelines/sources/UMBRELLA_GOVERNORS.md) |

## Open the original property map

The public website has neighborhood maps but no address lookup. To open the original map, you need the separately held research checkout with its map database and locked environment in place. From `explorations/who-owns-philly`, run:

```sh
uv run --locked --offline who-owns-philly serve
```

Open the local address printed in the terminal. [About the property map](PROJECT.md) explains what you can look up and how to read the rankings.

## Verify the research without downloading data

From the same directory, use the existing local archives:

```sh
uv run --locked --offline python -m who_owns_philly.umbrella_snapshot
uv run --locked --offline python -m who_owns_philly.review_snapshot
```

These commands check the archived members against the research checkout, including the original publication sources. The [archive list](https://philly.horv.co/explorations/who-owns-philly/#reproduce) gives the local paths and checksums. See the [assessment and map](PUBLIC_SOURCES.md#assessment-and-map-replay), [purchase](https://philly.horv.co/explorations/who-owns-philly/money-in-motion/MONEY_IN_MOTION_REPLAY.md), [company](https://philly.horv.co/explorations/who-owns-philly/capital-pipelines/CORPORATE_UMBRELLAS_REPLAY.md) and [follow-up](https://philly.horv.co/explorations/who-owns-philly/money-in-motion/RECORD_CHECKS_REPLAY.md) instructions for the individual checks. The public site does not serve the working parcel or transaction files.

## Check the reader before publication

From `explorations/who-owns-philly` in the public checkout, with Bun, Python and a local Playwright and Chromium installation, run:

```sh
bash tests/verify_reader.sh
```

Set `PLAYWRIGHT_MODULE` and `CHROMIUM_EXECUTABLE` if the local browser tools are not on the default paths. The gate builds for the domain root and the project subpath, verifies the downloads and opens the pages on loopback. To also check the figures and chart labels against the original archives, set `PHILLY_RESEARCH_ROOT` to the absolute path of the study directory in the separate research checkout. It leaves the domain build in `website/dist`. It does not deploy.
