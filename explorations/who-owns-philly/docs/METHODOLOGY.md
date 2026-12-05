# Methodology and reproducibility

[Back to the story](README.md). The [source notes and downloads](https://philly.horv.co/explorations/who-owns-philly/#methodology) follow the story. The [neighborhood and census tract maps](https://philly.horv.co/explorations/who-owns-philly/#neighborhood-maps) appear alongside the reporting. The links here work in the research checkout.

| Question | Records and decisions |
| --- | --- |
| Who holds the property value? | [Private holdings and address counts](map/PRIVATE_HOLDINGS.md), [ranking by assessed value](sources/REOPEN_VALUES.md), [housing and expensive sites](sources/W8_SECTORS.md) |
| Who buys homes, and who lends? | [Purchase dates and prices](sources/MOTION_COMPARISON.md), [gross resale spreads](sources/MOTION_FLIPS.md), [direct mailing evidence](sources/W8_GEOGRAPHY_EXTENDED.md), [recorded assignments](sources/UMBRELLA_ASSIGNMENTS.md) |
| What happened on the properties? | [Repeat complaint counts](sources/W7_HOLDOUT.md), [reports matched to citations](sources/W7_FUNNEL.md), [Homestead and rental license dates](sources/W6_HOMESTEAD.md), [public land and completed home sales](sources/W6_LAND.md), [conditions after resale](sources/REVIEW_RESALES.md) |
| What ownership records are missing? | [What a rental license actually discloses](sources/UMBRELLA_LICENSES.md), [state company filings](sources/UMBRELLA_GOVERNORS.md), [when a parent can be identified](sources/FOLLOW_THE_MONEY.md) |

## Open the original property map

From `explorations/who-owns-philly`, with the existing map database in place:

```sh
uv run --locked --offline who-owns-philly serve
```

Open the loopback address printed in the terminal. [Map construction and ranking guide](../README.md) · [Map sources](map/MAP_SOURCES.md) · [Original project brief](archive/PROJECT_BRIEF.md).

## Verify the research without downloading data

From the same directory, use the existing local archives:

```sh
uv run --locked --offline python -m who_owns_philly.umbrella_snapshot
uv run --locked --offline python -m who_owns_philly.review_snapshot
```

These commands check the archived members against the checkout, including the original publication sources. The [assessment](WAVE8_REPLAY.md), [purchase](MONEY_IN_MOTION_REPLAY.md), [company](CORPORATE_UMBRELLAS_REPLAY.md) and [follow-up](RECORD_CHECKS_REPLAY.md) guides give the individual archive paths, seals and replay instructions. The public site does not serve the working parcel or transaction files.

## Check the reader before publication

With Bun, the locked Python environment and a local Playwright and Chromium installation, run:

```sh
bash tests/verify_reader.sh
```

Set `PLAYWRIGHT_MODULE` and `CHROMIUM_EXECUTABLE` if the local browser tools are not on the default paths. The gate builds for the domain root and the project subpath, checks quantitative sentences and chart labels against the archived results, and opens the pages on loopback. It leaves the domain build in `website/dist`. It does not deploy.
