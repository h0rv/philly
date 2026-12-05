# How to check the mortgage and resale follow-up

Public replay extract. The follow-up is a companion to Money in motion. These steps require the separate research checkout, not just the public notes. Checking the ZIP verifies the archived files. It does not recompute a finding from the original records.

1. In the research checkout's exploration directory, check the companion inventory and bundle against their recorded SHA-256 checksums. Run `uv run --locked --offline python -m who_owns_philly.review_snapshot` to verify the companion, the original transaction archive and its seven predecessors. If rebuilding the companion, write a new copy in a temporary directory and compare bytes. Do not replace the original.
2. With the original source editions and locked environment in place, run `uv run --locked --offline python -m who_owns_philly.review_mortgages`. Reconcile the 40,323 company mortgages first. Then check the narrower link from a screened purchase to one mortgage and a resale. There were 426 strict purchase links, not 426 identified institutions.
3. Run `uv run --locked --offline python -m who_owns_philly.review_resales verify`. Start with the same 2,093 resale pairs. Verify permit groups before applying each source's dates and excluding intervening title events. Compare the count of public 311 requests or citations separately from the count of resales with any event.

Compare the regenerated aggregates with the archived results and run the archived tests offline. A date outside source coverage is missing evidence, not a year with zero events. No new record requests are needed.
