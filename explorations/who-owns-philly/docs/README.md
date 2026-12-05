# Who owns Philly?

The names with the most Philadelphia addresses and the names holding the most property value are different lists. The assessor can tell you whose name is on each tax bill. Finding the companies behind those names takes a different set of records.

This branch contains the [reader source](../../../website/src/components/WhoOwnsReader.astro) and its [verification checks](../tests/verify_reader.sh). A clean checkout builds the website but leaves the story out of the gallery. The complete reader builds in the research checkout with its verified files present. The parcel database, research releases and downloadable evidence are not included in this commit.

* **The core split.** The top owners by value hold a larger share of assessed dollars than the top owners by address count hold of addresses. That difference persists when the most expensive sites come out of the calculation.
* **Buyers and lenders.** Deeds show company purchases and quick resales. Mortgage assignments name institutions that received the right to collect on debt. The tax bill's mailing destination alone cannot tell us where the purchase money came from.
* **What hits residents.** Owners whose properties drew the most complaints in one year still accounted for a large share the next year. Some resales of public land matched Turn the Key settlements for affordable home purchases.
* **The transparency wall.** A company can share a lender or use another company's commercial license. Neither record tells us that the two companies have the same owner.

[Methodology and reproducibility](METHODOLOGY.md) · [About the property map](PROJECT.md)
