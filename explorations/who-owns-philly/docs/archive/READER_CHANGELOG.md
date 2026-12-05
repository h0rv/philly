# Public reader changelog

## Public website edition

The first public build served a placeholder because it depended on research files that were not in the repository. The website now builds from a small set of public tables, maps and notes. These keep the findings but leave out individual cases, source record numbers and small groups’ assessed dollar amounts. The research checkout still holds the originals. The build checks the finished article and every download before the site can deploy.

## Story and graphics pass

Three linked takeaways now open the story. The financing diagram distinguishes buyers named on deeds from lenders and the companies that receive debt rights. The quick resale graphic puts median price changes beside the permit count. Neither graphic treats a debt transfer as a home sale or a price increase as profit.

The residents section shows the owners’ share of properties beside their share of the following year’s complaints, before the separate citation comparison. Readers can expand the assessment year and tract selection notes in place. The final section gives renters the deadline for the City’s first Safe Healthy Homes report and explains whose names the law requires.

## Single page newspaper edition

Readers can now scroll from the opening assessment chart to the last company filing without changing pages. A map of Philadelphia opens the story. The housing map, company maps and interactive atlas sit beside the reporting they explain. The atlas lets readers compare tax mail and housing pressure by neighborhood or filings by census tract. These are different measures, not a score for a landlord or a building. The property lookup, source notes and downloads follow the story. Earlier chapter links still take readers to the relevant passage.

The atlas now opens on licensed rentals with tax mail outside Philadelphia. Map percentages are rounded for display; the downloads and color bins still use the original values. The complaints comparison gives the selected owners’ share of residential accounts beside their share of reports. The tract map explains how its list differs from the purchase comparison.

**Assessment date correction.** The earlier wording said the chart did not use next year’s values. The chart uses the property file last modified November 23, 2026 and downloaded December 2. Its market values agree with the 2027 assessment history wherever a match was possible. Four private accounts had no match. We corrected the description, not the chart values. See the [assessment history check](https://philly.horv.co/explorations/who-owns-philly/#assessment-check).

## Previous four page edition

The previous edition ran to 993 words including chart labels and sources, about five minutes at 200 words per minute. Its editorial and verification notes follow.

| Change | What the reader sees |
| --- | --- |
| Opening and ownership | “The short answer” replaces the dashboard introduction. One chart ranks private owners separately by street addresses, assessed dollars, housing value and value without the costliest sites. The story distinguishes today's roll from the next year's assessments. |
| Buyers and financing | One chapter follows deeds, mortgages and quick resales. It defines the sale window, separates tax mail from residence and tells readers what price jumps leave out. Kiavi and Toorak appear in their recorded mortgage roles. The lender leaderboard, entity tables and two tract maps are off the main reading path. |
| What tenants face | One chart compares like complaints, separate from the finding about the following year's calls. Four short claim checks cover addresses, Homestead, Turn the Key and complaints made before a buyer took title. Ticket closure is not a repair date. |
| Transparency and help | Four entries identify the missing ownership and loan records. A resident callout links to the City's property search and tax programs. The reporting footer gives source dates, explains the use of AI and automation, and tells readers how to submit a correction without sharing private details. |
| Graphics and navigation | The charts have conclusion-first titles, directly labeled bars and visible dated sources. The optional maps retain keyboard controls and now carry a source inside the map caption. The site has article metadata and a share image with a text description. Old bookmarks and all reviewed downloads still work. ZIP paths, checksums and replay commands remain in the methods appendix. |

## Before and after

* “208,323 of 556,055 owner/address pairs” became “Street addresses,” with the counting rule beside the chart: “We counted each address once per owner name.”
* “The median difference before costs” became “the median price jump,” followed by: “That doesn't subtract repairs, taxes or closing costs.”
* “Compliance and transparency” became “Can you find the person behind the LLC?” The answer identifies exactly which public records fall short.

## Editorial decisions

* The licensed residential share is **35.6%** at one decimal place. Rounding 30,745 divided by 86,242 directly avoids double rounding.
* **33.9%** refers to purchases in **15 census tracts**, not whole neighborhoods. The **926** in the Kiavi comparison is a count of recorded borrower names, not verified independent LLCs.
* The archives support a January 1, 2027 valuation date, but do not establish when tax bills began mailing or the proposed Act 29 repair-contact claim. Neither unsupported detail appears. The reporting does not claim to rule out hidden ownership or establish the origin of investors' capital.

## Verification

The [local release gate](../../tests/verify_reader.sh) passed at `/` and `/philly/`. It checked 113 quantitative mentions, including dates, against sealed sources, verified 35 attachments byte for byte and checked the interactive map values. Desktop and phone checks passed by keyboard, with JavaScript on and off, with no page or console errors. Off-site service links were not requested during these offline checks.

All 811 original exploration tests, 15 editorial verification tests and 526 library tests passed. Formatting, lint and type checks passed. All ten local ZIPs (nine main studies and the separate mortgage and resale follow-up), all 26 checksum files in `evidence/` and the original map database retained the same contents, sizes and modification times. No new data was fetched. Nothing was deployed.
