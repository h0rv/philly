"""Offline release gate. From the repo root, after building the website:

uv run --offline --no-project python explorations/who-owns-philly/tests/check_reader_facts.py

Fail closed: changing a quantitative sentence or chart label requires reviewing its
context AND its named receipt selector in reader_receipts.py. No page-wide pool of
allowed numbers. Check archived figures against their ZIPs and public extracts
against their own release inventory.
"""

from __future__ import annotations

import argparse
import re
import sys
from collections.abc import Iterator
from dataclasses import dataclass, field
from decimal import Decimal
from html.parser import HTMLParser
from itertools import groupby
from pathlib import Path
from urllib.parse import urljoin, urlsplit
from zipfile import BadZipFile

from reader_receipts import (
    Facts,
    Receipts,
    buyer_facts,
    core_facts,
    digest,
    map_facts,
    plate_facts,
    residents_facts,
    sealed_bundles,
    transparency_facts,
)

STUDY = Path(__file__).resolve().parents[1]
REPO = STUDY.parents[1]
SITE = REPO / "website/dist/explorations/who-owns-philly"
CHAPTER_HEADINGS = {
    "ownership": "The short answer",
    "buyers": "Are foreign buyers or Wall Street taking over?",
    "residents": "Where did residents keep reporting problems?",
    "transparency": "Can you find the person behind the LLC?",
}
METHODS = "methodology"
MAPS = "neighborhood-maps"
ALIAS = "capital-pipelines"
REDIRECTS = {
    "money-in-motion": "buyers",
    "residents": "residents",
    "transparency": "transparency",
    METHODS: METHODS,
    ALIAS: "financing",
}
# Vocabulary is a detector, never an allowlist. Catch embedded digits in unknown
# identifiers, signed/scaled figures, spelled-out quantities, fractions and ranks.
FIGURE = re.compile(
    r"\d[\d,]*(?:\.\d+)?%?|[¼½¾⅐-⅞]|\b(?:zero|one|two|three|four|five|six|seven|eight|nine|ten|eleven|twelve|"
    r"\w+teen|twenty|thirty|forty|fifty|sixty|seventy|eighty|ninety|hundred|thousand|million|billion|trillion|"
    r"once|twice|double|triple|half|quarter|dozen|decade|first|second|third|fourth|fifth|sixth|seventh|eighth|ninth|tenth)s?\b",
    re.I,
)


@dataclass(frozen=True)
class Chart:
    headline: str
    caption: str
    source: str
    rows: tuple[str, ...]


CHARTS = {
    "ownership": Chart(
        "The top {quintile} holds more than half of Philadelphia's housing value",
        "We ranked the names on private property records separately for each measure",
        "Source: Philadelphia Office of Property Assessment, file last modified {opa_updated}; downloaded {roll_collected}",
        (
            "Street addresses {addr_pct:.1f}%",
            "Assessed value of all private property {all_pct:.1f}% ${all_top_bn:.1f} billion",
            "Assessed value of housing alone {housing_pct:.1f}% ${housing_top_bn:.1f} billion",
            "Assessed value after removing the {excluded} most valuable sites {ex_pct:.1f}%",
        ),
    ),
    "buyers": Chart(
        "Companies made more than a quarter of the recent home purchases we could compare",
        "We compared sales recorded {start} through {cutoff} each year, including those where we couldn't tell the buyer type",
        "Source: Philadelphia Department of Records, deeds through {resale_end}",
        (
            "{year2015} {company2015:.1f}%",
            "{year2025} {company2025:.1f}%",
            "{year2026} {company2026:.1f}%",
        ),
    ),
    "residents/concentration": Chart(
        "These owners drew a larger share of complaints than their share of properties",
        "We ranked owners by their {select_year} complaints and followed the top {top_pct:.0f}% into the next year. Both bars compare them with all owners in the scattered group, including those with no complaints",
        "Source: Philadelphia property accounts and 311 housing complaints from {select_year} and {test_year}",
        (
            "Residential accounts {account_pct:.1f}%",
            "Housing complaints in {test_year} {ticket_pct:.1f}%",
        ),
    ),
    "residents": Chart(
        "About a {cite_fraction} of comparable complaints had a citation within {cite_days} days",
        "In a separate comparison, inspectors cited violations after a similar share of complaints in both groups. We ranked owners using both years and matched complaints after purchase by area, housing type and issue",
        "Source: Philadelphia 311 reports from {select_year} and {test_year} and same-case citations from Licenses and Inspections through {citations_end}",
        (
            "Portfolios with the most reports (top {top_pct:.0f}%) {cite_pct:.1f}%",
            "Owners with one property address {single_pct:.1f}%",
        ),
    ),
}

# Each string is ONE rendered chart row or sentence. All are required for the
# stated topic. Templates bind the label, numerator, denominator, units, window,
# and rounding together; e.g., swapping two correct percentages must fail.
TEMPLATES: dict[str, tuple[str, ...]] = {
    "ownership": (
        "One lender can finance hundreds of company borrowers without owning their homes",
        "A rowhouse and an apartment tower can each count as one street address",
        "We counted each address once per owner name",
    ),
    "ownership/takeaways": (
        "Property value No single name holds most private street addresses",
        "The top {quintile} holds {all_pct:.1f}% of private property value, or {housing_pct:.1f}% when ranked on housing alone",
        "Home sales Companies bought over 1 in 4 homes in the {year2026} sales we checked",
        "Across the study, {unmatched_company:.1f}% of company purchases had no mortgage match on the home within {window} days of sale",
        "Median resale jumps before costs were ${median180:,} within {days180} days and ${median365:,} within {days365} days",
        "For most resales within a year, we found no record of the City issuing a building permit for that home between the two sales",
        "Housing complaints Among owners with scattered properties, the {top_pct:.0f}% with the most complaints held {account_pct:.1f}% of residential accounts but drew {ticket_pct:.1f}% of complaints the following year",
        "A deed can name an LLC without naming the person behind it",
    ),
    "ownership/assessment-check": (
        "The City's {history_year} assessments take effect {valuation_start}",
        "Those values matched the {history_year} assessments for every account we could check",
        "{unmatched_private} private accounts had no match",
        "We kept their file values, so we cannot assign the whole chart to a single tax year",
    ),
    "buyers/tract-check": ("The two lists share {tract_overlap} tracts",),
    "buyers": (
        "Of the {outside:,} private property accounts with mail going outside Philadelphia, we could confirm a foreign mailing address for only {foreign}",
        "More than a third of private property accounts with active residential rental licenses ({licensed_pct:.1f}%) had mail going outside the city",
        "In {tract_n} census tracts we picked for falling homeownership and rising costs, companies made {tract_pct:.1f}% of purchases from {tract_start} through {tract_end}",
        "Where we could check the full {window} days before and after the sale, we found no mortgage filed on the property for {unmatched_company:.1f}% of company purchases and {unmatched_individual:.1f}% of purchases under personal names",
    ),
    "buyers/financing": (
        "Kiavi, formerly LendingHome, appeared on {kiavi_mortgages:,} mortgages across {kiavi_borrowers} company borrower names",
        "Separate records show {lhome} transfers from Kiavi or LendingHome to LHOME trusts and {toorak} from Commercial Lender LLC to Toorak Capital Partners",
        "A shared lender shows a financing pipeline, not common ownership",
        "A transfer gives the recipient rights to the debt, not the home",
        "No shared loan number ties these transfers to a specific mortgage",
        "Source: Philadelphia Department of Records, mortgages and transfers of mortgage rights, {assign_start} through {assign_end}",
    ),
    "buyers/resales": (
        "Median price jump",
        "Resold within {days180} days ${median180:,}",
        "Resold within {days365} days ${median365:,}",
        "For about {no_permit_pct:.0f}% of resales within a year, we found no record of the City issuing a building permit for that home between purchase and resale",
        "That was {no_permit:,} of the {pairs365:,} resales we checked",
        "Price jump is not net profit, and cosmetic work does not always require a permit",
        "Sources: Philadelphia Department of Records, deeds from {resale_start} through {resale_end}; Philadelphia Department of Licenses and Inspections, building permits and citations; Philly311 complaint records",
    ),
    "residents": (
        "We counted {select_year} housing complaints to 311 for owners listed at {min_sites} or more street addresses in at least {min_locations} distinct locations",
        "Several calls can describe one problem",
        "For the same issue in the same tract, we compared groups with at least {min_per_arm_word} closed tickets",
        "The City closed tickets in a median of {closure_top:.1f} days for the top {decile} and {closure_single:.1f} days for owners with a single address",
        "What the records say about four common claims",
        "“A {quintile} of owners hold {pareto}% of the addresses.”",
        "An owner can live in one unit and rent another",
        "Of {overlap:,} properties with both records, {date_matches} single-family homes warranted review after deed and license checks",
        "{homestead_ten} remained after excluding unclear deeds; neither count proves fraud",
        "Of {resales_in_window} resales during the period in the City's closing register, {ttk} were Turn the Key affordable home purchases",
        "At one portfolio's properties, {example_before} of {example_tickets} reports came before the company bought them",
    ),
    "transparency": (
        "We checked {titles} companies that received City assessments outside Pennsylvania",
        "{signed} filings named a member without giving that person's share",
        "None established who ultimately owned the companies; the citywide share remains unknown",
        "Companies formed in the U.S. don't have to report their owners to the federal financial crimes agency",
        "Its ownership reports were never public",
        "No shared loan number tied the transfers we checked to specific mortgages",
        "The public files omit those disclosures and verified agent appointments",
        "Philadelphia's Safe Healthy Homes Act took effect {report_law_effective}",
        "The Department of Licenses and Inspections must publish its first report on rental owners by {report_due}",
        "It must name owners whose properties have certain open violations for serious hazards or orders to shut down, but it need not name the people behind each LLC",
        "We found no public bulk download of their {pa1} or {pa2} annual reports",
    ),
    METHODS: (
        "We counted each street address once per group",
        "We measured each price change from the two deeds for the same property",
        "Original ZIP files and SHA-256 checksums",
    ),
    "ownership/locator": (
        "Simplified boundaries: Robert Cheetham / OpenDataPhilly · CC BY",
    ),
    "buyers/housing-map": (
        "We ranked {housing_ranked} tracts where the estimated share of households that owned their homes fell",
        "In those tracts, median rent rose after inflation and assessments rose on the same set of homes",
        "{housing_selected} highest ranked tracts",
        "Other ranked tracts",
        "Not ranked",
        "We left tracts unranked if they lacked comparable records or did not show all of these changes",
        "Where falling homeownership, rising rents and company buying overlapped",
        "This map includes company buying",
        "The purchase comparison above used housing changes alone",
        "The records do not tell us whether a purchase caused anyone to move",
        "Sources: Census Bureau household surveys for {survey_old} and {survey_new}",
        "Philadelphia property records include assessments for tax years {tax_start} to {tax_end}",
    ),
    "buyers/interests-map": (
        "Each map counts assessment accounts by census tract",
        "RAD Diversified REIT Inc held direct title to {rad_accounts} accounts in {rad_tracts} tracts",
        "{sfr_companies} numbered SFR3 LLCs held {sfr_accounts} accounts in {sfr_tracts} tracts",
        "Their filings named a common member but did not establish a parent company",
        "No record meeting the test",
        "{bucket_low}",
        "{bucket_middle}",
        "{bucket_high}",
        "White means we did not verify an account in that tract for that map",
        "Other holdings may exist",
        "Sources: Philadelphia deeds recorded through {deed_snapshot}, the {roll_snapshot} assessment roll and signed Kentucky company filings",
    ),
    MAPS: (
        "University City ranked first among {ranked} neighborhoods in the housing pressure comparison",
        "Of {filed:,} eviction filings, {placed:,} could be placed in a census tract",
        "These filings cover {from_month} through {to_month}",
        "An unavailable value is not zero",
        "The neighborhood outlines are simplified from Philadelphia Neighborhoods by Robert Cheetham, published by OpenDataPhilly under {license}",
        "The {tract_year} census tract boundaries are from the City of Philadelphia",
        "Eviction Tracking System: Version {ets}",
        "Princeton: Princeton University, {ets_year}",
    ),
}


TRUST_ROWS = (
    "We downloaded the City's property assessments and rental licenses on {roll_collected}",
    "Deeds and mortgages: recordings through {assign_end}",
    "Housing complaints: {ticket_start} through {ticket_end}",
    "Code citations: through {citations_end}",
    "Pennsylvania company register: {pa_snapshot}",
)


def clean(s: str) -> str:
    text = " ".join(s.replace("’", "'").split())
    return re.sub(r"\s+([,.;:!?])", r"\1", text).rstrip(".!?")


VOID = set(
    "area base br col embed hr img input link meta param source track wbr".split()
)
BLOCK = set(
    "#document address article aside blockquote dd details div dl dt figcaption figure footer h1 h2 h3 h4 h5 h6 header li main nav ol p pre section summary table title tr ul".split()
)
SKIP = {"script", "style", "template"}
HIDDEN_STYLE = re.compile(
    r"(?:^|;)\s*(?:display\s*:\s*none|visibility\s*:\s*(?:hidden|collapse)|content-visibility\s*:\s*hidden)\s*(?:!\s*important\s*)?(?:;|$)",
    re.I,
)


@dataclass(eq=False, slots=True)
class Element:
    tag: str
    attrs: dict[str, str]
    parent: Element | None = field(default=None, repr=False)
    children: list[Element | str] = field(default_factory=list, repr=False)

    def ancestors(self) -> Iterator[Element]:
        node: Element | None = self
        while node is not None:
            yield node
            node = node.parent

    def elements(self) -> Iterator[Element]:
        yield self
        for child in self.children:
            if isinstance(child, Element):
                yield from child.elements()

    def strings(self) -> Iterator[tuple[Element, str]]:
        if self.tag in SKIP:
            return
        for child in self.children:
            if isinstance(child, Element):
                yield from child.strings()
            elif child.strip():
                yield self, child

    def text(self) -> str:
        return clean(" ".join(text for _, text in self.strings()))

    def readable_text(self) -> str:
        return clean(
            " ".join(text for node, text in self.strings() if not node.hidden())
        )

    def hidden(self, *, closed_details: bool = False) -> bool:
        return any(
            node.tag in SKIP | {"noscript"}
            or bool({"hidden", "inert"} & node.attrs.keys())
            or node.attrs.get("aria-hidden", "").lower() == "true"
            or HIDDEN_STYLE.search(node.attrs.get("style", ""))
            or (closed_details and node.tag == "details" and "open" not in node.attrs)
            for node in self.ancestors()
        )


class Reader(HTMLParser):
    """A small strict tree for static HTML, including SVG, noscript and details."""

    def __init__(self, html: str) -> None:
        super().__init__()
        self.root = Element("#document", {})
        self.current = self.root
        self.feed(html)
        self.close()
        if self.current is not self.root:
            raise ValueError(f"Unclosed HTML: <{self.current.tag}>")
        if not self.root.text():
            raise ValueError("Empty page")

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        a = {k: v or "" for k, v in attrs}
        if len(a) != len(attrs):
            raise ValueError(f"Duplicate HTML attribute on <{tag}>")
        node = Element(tag, a, self.current)
        self.current.children.append(node)
        if tag not in VOID:
            self.current = node

    def handle_endtag(self, tag: str) -> None:
        if tag not in VOID:
            if self.current.tag != tag or self.current.parent is None:
                raise ValueError(f"Unbalanced HTML: </{tag}>")
            self.current = self.current.parent

    def handle_data(self, data: str) -> None:
        self.current.children.append(data)


def only(nodes: Iterator[Element], label: str) -> Element:
    found = list(nodes)
    if len(found) != 1:
        raise ValueError(f"Expected exactly one {label}; found {len(found)}")
    return found[0]


def one_marker(page: Element, key: str) -> Element:
    return only((n for n in page.elements() if key in n.attrs), f"[{key}]")


def check_disclosure(node: Element, anchor: str, *, expanded: bool = False) -> None:
    if (
        node.tag != "details"
        or node.attrs.get("id") != anchor
        or ("open" in node.attrs) != expanded
    ):
        raise ValueError(f"Wrong disclosure for #{anchor}")
    summary = only(
        (n for n in node.children if isinstance(n, Element) and n.tag == "summary"),
        f"#{anchor} summary",
    )
    if not summary.readable_text():
        raise ValueError(f"Missing usable summary for #{anchor}")


METHOD_FOLDS = (
    "holdings",
    "conditions",
    "purchases",
    "resale-methods",
    "company-records",
    "reproduce",
)


def check_structure(page: Element) -> dict[Element, str]:
    """Only the actual, visible story sections may supply chapter evidence."""
    story = one_marker(page, "data-reader-story")
    if story.tag != "article" or story.hidden(closed_details=True):
        raise ValueError("Missing visible story article")
    regions = {}
    ids = {}
    chapters = []
    for node in page.elements():
        if anchor := node.attrs.get("id"):
            if anchor in ids:
                raise ValueError(f"Duplicate HTML id: {anchor}")
            ids[anchor] = node
        if "data-reader-chapter" in node.attrs:
            chapter = node.attrs["data-reader-chapter"]
            if (
                chapter not in CHAPTER_HEADINGS
                or node.tag != "section"
                or chapter != anchor
                or story not in node.ancestors()
                or node.hidden(closed_details=True)
                or any(p in regions for p in node.ancestors())
            ):
                raise ValueError(f"Invalid, nested or hidden chapter: {chapter!r}")
            chapters.append(chapter)
            regions[node] = chapter
            title = only(
                (
                    n
                    for n in node.elements()
                    if n.tag == "h2" and n.text() == clean(CHAPTER_HEADINGS[chapter])
                ),
                f"#{chapter} headline",
            )
            if (
                title.hidden(closed_details=True)
                or title.readable_text() != title.text()
            ):
                raise ValueError(f"Hidden headline: #{chapter}")
    if chapters != list(CHAPTER_HEADINGS):
        raise ValueError(f"Missing, duplicated or unordered chapters: {chapters}")
    headline = only((n for n in page.elements() if n.tag == "h1"), "feature h1")
    if (
        headline.readable_text() != clean("Who owns Philly?")
        or ids["ownership"] not in headline.ancestors()
        or headline.hidden(closed_details=True)
    ):
        raise ValueError("Missing visible ownership headline")
    for key in (METHODS, "help", "trust", MAPS):
        node = (
            ids.get(MAPS)
            if key == MAPS
            else one_marker(
                page, "data-reader-" + ("methods" if key == METHODS else key)
            )
        )
        if (
            node is None
            or (story in node.ancestors()) != (key == MAPS)
            or any(p in regions for p in node.ancestors())
        ):
            raise ValueError(f"Missing or misplaced {key} section")
        if key in (METHODS, MAPS):
            check_disclosure(node, key, expanded=key == MAPS)
        if key == METHODS:
            for anchor in METHOD_FOLDS:
                fold = ids.get(anchor)
                if fold is None or node not in fold.ancestors():
                    raise ValueError(f"Missing methodology disclosure: #{anchor}")
                check_disclosure(fold, anchor)
        if (
            node.hidden()
            or not node.readable_text()
            or (node.parent is not None and node.parent.hidden(closed_details=True))
        ):
            raise ValueError(f"Hidden or empty {key} section")
        regions[node] = key
    if [regions[n] for n in story.elements() if n in regions] != [
        "ownership",
        "buyers",
        MAPS,
        "residents",
        "transparency",
    ]:
        raise ValueError("Map atlas must follow the buyers chapter")
    return regions


def labels(node: Element) -> Iterator[str]:
    for key in (
        "alt",
        "title",
        "aria-label",
        "aria-valuetext",
        "aria-valuenow",
        "placeholder",
    ):
        if text := node.attrs.get(key):
            yield text
    if node.tag == "meta" and (
        node.attrs.get("name")
        in {"description", "twitter:title", "twitter:description", "twitter:image:alt"}
        or node.attrs.get("property") in {"og:title", "og:description", "og:image:alt"}
    ):
        yield node.attrs.get("content", "")


def region(node: Element, regions: dict[Element, str]) -> str:
    return next((regions[n] for n in node.ancestors() if n in regions), "page")


def blocks(
    page: Element, regions: dict[Element, str]
) -> Iterator[tuple[Element, str, bool]]:
    # Nearest row wins over its nested divs: keep year, value and units together.
    def owner(piece: tuple[Element, str]) -> tuple[Element, bool]:
        node, _ = piece
        parents = list(node.ancestors())
        block = next((n for n in parents if n.tag in {"li", "tr"}), None) or next(
            n for n in parents if n.tag in BLOCK
        )
        hidden = node.hidden(
            closed_details=region(node, regions)
            not in (
                METHODS,
                MAPS,
                "buyers/interests-map",
                "ownership/assessment-check",
                "buyers/tract-check",
            )
        )
        return block, hidden

    for (node, hidden), pieces in groupby(page.strings(), owner):
        yield node, clean(" ".join(text for _, text in pieces)), not hidden
    for node in page.elements():
        if not any(n.tag in SKIP for n in node.ancestors()):
            for label in labels(node):
                # Accessible names are audited, but cannot replace the printed copy.
                yield node, clean(label), False


def check_copy(
    page: Element, regions: dict[Element, str], expected: dict[str, set[str]]
) -> dict[str, int]:
    seen = {key: set() for key in expected}
    counts = dict.fromkeys(expected, 0)
    for node, block, readable in blocks(page, regions):
        key = region(node, regions)
        for sentence in re.split(r"(?<=[.!?])\s+(?=[A-Z0-9])", block):
            text = clean(sentence)
            tokens = FIGURE.findall(text)
            if (
                key in CHAPTER_HEADINGS
                and text.startswith("Source:")
                and not any(n.tag == "figure" for n in node.ancestors())
            ):
                raise ValueError(f"Chart source is outside its figure: {text}")
            if text in expected.get(key, set()):
                if readable:
                    if text in seen[key]:
                        raise ValueError(
                            f"Duplicate reviewed claim in #{key}: {text!r}"
                        )
                    seen[key].add(text)
                    counts[key] += len(tokens)
            elif tokens:
                raise ValueError(f"Unverified quantitative copy in #{key}: {text!r}")
    for key, required in expected.items():
        if missing := required - seen[key]:
            raise ValueError(f"Missing reviewed claim in #{key}: {min(missing)!r}")
    return counts


def check_bars(chart: Element, expected: set[str]) -> None:
    rows = [n for n in chart.elements() if n.tag == "li"]
    if not rows or {n.text() for n in rows} != expected or len(rows) != len(expected):
        raise ValueError("Missing, duplicated or mislabeled chart rows")
    for row in rows:
        bar = only(
            (n for n in row.elements() if n.tag == "span" and "style" in n.attrs),
            "chart bar width per row",
        )
        m = re.fullmatch(r"\s*width:\s*(\d+(?:\.\d+)?)%;?\s*", bar.attrs["style"])
        percentages = [
            Decimal(t[:-1])
            for t in row.text().split()
            if re.fullmatch(r"\d+(?:\.\d+)?%", t)
        ]
        if not m or percentages != [Decimal(m[1])]:
            raise ValueError(f"Chart width does not match its row: {row.text()}")


def check_plate(
    section: Element,
    plate: str,
    file: str,
    table: str,
    alts: tuple[str, ...],
    canonical: str,
    caption_claim: str,
) -> Element:
    image = urljoin(canonical, "methodology/figures/" + file)
    figure = only(
        (
            n
            for n in section.elements()
            if n.tag == "figure"
            and any(
                i.tag == "img" and urljoin(canonical, i.attrs.get("src", "")) == image
                for i in n.elements()
            )
        ),
        f"buyers {plate} figure",
    )
    images = [n for n in figure.elements() if n.tag == "img"]
    if tuple(clean(i.attrs.get("alt", "")) for i in images) != alts or any(
        urljoin(canonical, i.attrs.get("src", "")) != image or i.hidden()
        for i in images
    ):
        raise ValueError(f"Missing accessible reviewed image in {plate}")
    caption = only(
        (
            n
            for n in figure.children
            if isinstance(n, Element) and n.tag == "figcaption"
        ),
        f"{plate} figcaption",
    )
    if caption_claim not in caption.readable_text() or figure.hidden(
        closed_details=plate == "housing-map"
    ):
        raise ValueError(f"Hidden or uncaptioned {plate}")
    if plate == "interests-map":
        fold = only(
            (
                n
                for n in figure.ancestors()
                if n.tag == "details" and "open" not in n.attrs
            ),
            "company map disclosure",
        )
        only(
            (
                n
                for n in fold.children
                if isinstance(n, Element) and n.tag == "summary" and n.readable_text()
            ),
            "company map summary",
        )
    links = {
        urljoin(canonical, n.attrs["href"])
        for n in figure.elements()
        if n.tag == "a" and "href" in n.attrs and n.readable_text()
    }
    if not {image, urljoin(canonical, "money-in-motion/tables/" + table)} <= links:
        raise ValueError(f"Missing source links in {plate}")
    return figure


def check_figures(
    regions: dict[Element, str], f: Facts, canonical: str
) -> dict[Element, str]:
    figures = {}
    chapters = {
        key: section for section, key in regions.items() if key in CHAPTER_HEADINGS
    }
    for key, spec in CHARTS.items():
        section = chapters[key.partition("/")[0]]
        source = spec.source.format_map(f)
        chart = only(
            (
                n
                for n in section.elements()
                if n.tag == "figure"
                and any(child.text() == source for child in n.elements())
            ),
            f"#{key} chart with reviewed source",
        )
        caption = only(
            (
                n
                for n in chart.children
                if isinstance(n, Element) and n.tag == "figcaption"
            ),
            f"#{key} chart caption",
        )
        headline = only(
            (n for n in caption.elements() if n.tag == "h3"), f"#{key} chart headline"
        )
        if (
            headline.text() != spec.headline.format_map(f)
            or not chart.attrs.get("aria-labelledby")
            or chart.attrs["aria-labelledby"] != headline.attrs.get("id")
            or spec.caption.format_map(f) not in caption.text()
        ):
            raise ValueError(f"Unlabeled or unverified chart in #{key}")
        check_bars(chart, {t.format_map(f) for t in spec.rows})
        figures[chart] = key + "/bars"
        if key == "ownership":
            items = one_marker(section, "data-takeaways")
            if (
                items.tag != "ul"
                or items.hidden(closed_details=True)
                or sum(n.tag == "li" for n in items.elements()) != 3
            ):
                raise ValueError("Missing the visible three-item story summary")
            figures[items] = "ownership/takeaways"
            locator = one_marker(section, "data-philly-locator")
            if locator.tag != "figure" or locator.hidden(closed_details=True):
                raise ValueError("Missing ownership locator figure")
            credit = only(
                (n for n in locator.elements() if n.tag == "figcaption"),
                "locator attribution",
            )
            if credit.readable_text() != TEMPLATES["ownership/locator"][0]:
                raise ValueError("Missing locator attribution")
            figures[locator] = "ownership/locator"
        if key == "buyers":
            for subject in ("financing", "resales"):
                figure = only(
                    (
                        n
                        for n in section.elements()
                        if n.attrs.get("data-story-figure") == subject
                    ),
                    f"{subject} graphic",
                )
                if figure.tag != "figure" or figure.hidden(closed_details=True):
                    raise ValueError(f"Missing visible {subject} graphic")
                figures[figure] = f"buyers/{subject}"
            for plate, file, table, alts in [
                (
                    "housing-map",
                    "money-tracts.svg",
                    "motion-tracts.csv",
                    (
                        "The dark blue tracts include parts of {map_area1}, {map_area2} and {map_area3}".format_map(
                            f
                        ),
                    ),
                ),
                (
                    "interests-map",
                    "money-platforms.svg",
                    "motion-origins-platform-tracts.csv",
                    (
                        "Philadelphia tracts with accounts titled directly to RAD Diversified REIT Inc",
                        "Philadelphia tracts with accounts held by numbered companies whose filings named a shared member",
                    ),
                ),
            ]:
                claim = TEMPLATES["buyers/" + plate][0].format_map(f)
                figure = check_plate(
                    section, plate, file, table, alts, canonical, claim
                )
                if figure in figures:
                    raise ValueError(f"Ambiguous {plate}")
                figures[figure] = key + "/" + plate
    for chapter, anchor in (
        ("ownership", "assessment-check"),
        ("buyers", "tract-check"),
    ):
        parent = (
            chapters[chapter]
            if chapter == "ownership"
            else next(
                n for n, label in figures.items() if label == "buyers/housing-map"
            )
        )
        note = only(
            (n for n in parent.elements() if n.attrs.get("id") == anchor),
            f"#{anchor} note",
        )
        check_disclosure(note, anchor)
        if note.parent is None or note.parent.hidden(closed_details=True):
            raise ValueError(f"Unreachable disclosure: #{anchor}")
        figures[note] = f"{chapter}/{anchor}"
    return figures


def canonical_url(page: Element) -> str:
    link = only(
        (
            n
            for n in page.elements()
            if n.tag == "link" and "canonical" in n.attrs.get("rel", "").lower().split()
        ),
        "canonical link",
    )
    href = link.attrs.get("href", "")
    url = urlsplit(href)
    if (
        url.scheme not in {"http", "https"}
        or not url.netloc
        or not url.path.endswith("/explorations/who-owns-philly/")
        or url.query
        or url.fragment
    ):
        raise ValueError(f"Not the study canonical URL: {href!r}")
    return href


def check_redirect(html: str, route: str, canonical: str) -> None:
    page = Reader(html).root
    if canonical_url(page) != canonical or any(
        n.tag == "article"
        or "data-reader-chapter" in n.attrs
        or "data-reader-methods" in n.attrs
        for n in page.elements()
    ):
        raise ValueError(f"Not a static alias: {route}")
    # Allow any configured Pages base prefix, but not a different site or chapter.
    base = urljoin(canonical, route + "/")
    target = canonical + "#" + REDIRECTS[route]
    refresh = only(
        (
            n
            for n in page.elements()
            if n.tag == "meta"
            and n.attrs.get("http-equiv", "").lower() == "refresh"
            and any(p.tag == "head" for p in n.ancestors())
        ),
        f"/{route} refresh",
    )
    match = re.fullmatch(
        r"0\s*;\s*url\s*=\s*(\S+)", refresh.attrs.get("content", ""), re.I
    )
    if not match or urljoin(base, match[1]) != target:
        raise ValueError(f"Wrong redirect target for {route}; expected {target}")
    if not any(
        n.tag == "a"
        and urljoin(base, n.attrs.get("href", "")) == target
        and n.readable_text()
        and not n.hidden(closed_details=True)
        and any(p.tag == "body" for p in n.ancestors())
        for n in page.elements()
    ):
        raise ValueError(f"Missing accessible fallback link for /{route}")
    check_copy(page, {}, {})


# Public routes are a release inventory, not an open-ended scan for whatever is
# left after a build. A silently dropped CSV or a newly exposed ZIP member fails.
def public_receipts() -> dict[str, tuple[str, str]]:
    buying = "money-in-motion"
    stages = ("loans", "assignments", "licenses", "governors", "footprint")
    groups = [
        ("wave8", "evidence", "evidence", ["w8-site.json"]),
        (
            "motion",
            "methodology/figures",
            "docs",
            ["money-tracts.svg", "money-platforms.svg"],
        ),
        ("motion", buying, "docs", ["MONEY_IN_MOTION_REPLAY.md"]),
        (
            "motion",
            buying + "/sources",
            "docs/sources",
            [
                f"MOTION_{t}.md"
                for t in (
                    "PURCHASES",
                    "LENDERS",
                    "ORIGINS",
                    "TRACTS",
                    "FLIPS",
                    "COMPARISON",
                )
            ],
        ),
        (
            "motion",
            buying + "/tables",
            "evidence",
            [
                "motion-purchases-annual.csv",
                "motion-comparison.json",
                "motion-lenders.json",
                "motion-origins.csv",
                "motion-origins-platform-tracts.csv",
                "motion-tracts.csv",
                "motion-flips.json",
            ],
        ),
        ("review", buying, "docs", ["RECORD_CHECKS_REPLAY.md"]),
        (
            "review",
            buying + "/sources",
            "docs/sources",
            ["REVIEW_MORTGAGES.md", "REVIEW_RESALES.md"],
        ),
        (
            "review",
            buying + "/records",
            "evidence",
            ["review-mortgages.json", "review-resales.json"],
        ),
        ("umbrella", ALIAS, "docs", ["CORPORATE_UMBRELLAS_REPLAY.md"]),
        (
            "umbrella",
            ALIAS + "/sources",
            "docs/sources",
            ["REVIEW_MORTGAGES.md", *(f"UMBRELLA_{s.upper()}.md" for s in stages)],
        ),
        (
            "umbrella",
            ALIAS + "/records",
            "evidence",
            ["review-mortgages.json", *(f"umbrella-{s}.json" for s in stages)],
        ),
    ]
    return {
        f"{folder}/{name}": (bundle, f"{origin}/{name}")
        for bundle, folder, origin, names in groups
        for name in names
    }


def public_summaries(release: Path) -> dict[str, str]:
    """Use the separately reviewed download inventory, never internal case lists."""
    pins = {}
    for line in (release / "manifest.sha256").read_text().splitlines():
        match = re.fullmatch(r"([a-f0-9]{64})  (?:publication|docs)/([\w.-]+)", line)
        if not match or match[2] in pins:
            raise ValueError(f"Invalid or repeated publication entry: {line}")
        pins[match[2]] = match[1]
    renamed = {
        "UMBRELLA_GOVERNORS.md": "governors.md",
        "umbrella-governors.json": "governors.json",
    }
    # Unchanged SVGs are checked directly against sealed ZIP members instead.
    return {
        url: pins[renamed.get(name, name)]
        for url in public_receipts()
        if (name := Path(url).name) and not name.endswith(".svg")
    }


def check_downloads(
    site: Path, s: Receipts, *, public_summaries: dict[str, str] | None = None
) -> int:
    expected = public_receipts()
    pages = {"index.html", *(slug + "/index.html" for slug in REDIRECTS)}
    actual = {
        p.relative_to(site).as_posix() for p in site.rglob("*") if p.is_file()
    } - pages
    if actual != expected.keys():
        raise ValueError(
            f"Wrong attachment inventory: missing={sorted(expected.keys() - actual)}, unexpected={sorted(actual - expected.keys())}"
        )
    for path, (bundle, member) in expected.items():
        body = (site / path).read_bytes()
        if public_summaries is not None and path in public_summaries:
            if digest(body) != public_summaries[path]:
                raise ValueError(
                    f"Published summary differs from the reviewed public edition: {path}"
                )
        elif body != s.member(bundle, member):
            raise ValueError(
                f"Published attachment differs from {bundle}:{member}: {path}"
            )
    return len(expected)


def check_docs(study: Path, repo: Path, receipts: Receipts) -> None:
    # The repo README also documents unrelated software versions and CLI syntax.
    # Only its study-specific editorial copy is part of this investigation.
    root_doc = (repo / "README.md").read_text()
    sections = re.split(r"\n(?=## )", root_doc)
    relevant = []
    for section in sections:
        if m := re.search(r"^.*who[ -]owns[ -]philly.*$", section, re.I | re.M):
            relevant.append(section[m.start() :])
    if not relevant:
        raise ValueError("Missing investigation entry in project README")
    # The original map/engineering README is part of the sealed edition; never
    # rewrite its verified values just to make an editorial checker pass.
    frozen = study / "README.md"
    docs = [
        repo / "explorations/who-owns-philly/docs" / f
        for f in ("README.md", "METHODOLOGY.md", "PROJECT.md")
    ]
    if frozen.read_bytes() != receipts.member("wave8", "README.md"):
        raise ValueError(f"Original map README differs from sealed copy: {frozen}")
    definitions = (
        "The address chart counts a street address once for each recorded owner group.",
        "The rental tab counts licensed units, so one apartment building can rank high there and still count as a single address.",
        "Owners whose properties drew the most complaints in one year still accounted for a large share the next year.",
        "Neither record tells us that the two companies have the same owner.",
    )
    for path, body in [
        (repo / "README.md", "\n".join(relevant)),
        *((p, p.read_text()) for p in docs),
    ]:
        for definition in definitions:
            body = body.replace(definition, "")
        # Strip only the invisible destination, never the visible link/image label,
        # inline code, fences or headings. These indices don't publish statistics.
        body = re.sub(r"\]\([^()\s]+\)", "]", body)
        for line in body.splitlines():
            if FIGURE.search(line):
                raise ValueError(f"Unverified quantity or identifier in {path}: {line}")


def check(site: Path, study: Path = STUDY, repo: Path = REPO) -> str:
    s = Receipts(sealed_bundles(study))
    f: Facts = (
        core_facts(s)
        | buyer_facts(s)
        | residents_facts(s)
        | transparency_facts(s)
        | map_facts(s)
        | plate_facts(s)
    )
    page = Reader((site / "index.html").read_text()).root
    canonical = canonical_url(page)
    regions = check_structure(page)
    regions.update(check_figures(regions, f, canonical))
    expected = {
        key: {t.format_map(f) for t in templates}
        for key, templates in (TEMPLATES | {"trust": TRUST_ROWS}).items()
    }
    for chapter, chart in CHARTS.items():
        expected[chapter + "/bars"] = {
            t.format_map(f) for t in (chart.headline, chart.source, *chart.rows)
        }
        expected[chapter + "/bars"].update(chart.caption.format_map(f).split(". "))
    for key, archive in s.bundles.items():
        _, path = (
            (study / f"evidence/{key}-bundle.sha256").read_text().strip().split("  ")
        )
        expected[METHODS].add(f"{BUNDLE_LABELS[key]} {path} {digest(archive)}")
    counts = check_copy(page, regions, expected)
    targets = {n.attrs.get("id") for n in page.elements() if not n.hidden()}
    for route, target in REDIRECTS.items():
        if target not in targets:
            raise ValueError(f"Missing redirect destination: #{target}")
        check_redirect((site / route / "index.html").read_text(), route, canonical)
    summaries = public_summaries(repo / "explorations/who-owns-philly/publication")
    downloads = check_downloads(site, s, public_summaries=summaries)
    check_docs(study, repo, s)
    return (
        "Verified single-page story (numeric mentions by chapter: "
        + ", ".join(
            f"{chapter} {sum(v for k, v in counts.items() if k.split('/')[0] == chapter)}"
            for chapter in CHAPTER_HEADINGS
        )
        + f"), {len(REDIRECTS)} static redirects, "
        f"5 study documents/indexes, {downloads - len(summaries)} archival maps, {len(summaries)} public extract URLs, "
        f"{len(s.used)} checked ZIP members, {len(s.bundles)} sealed ZIPs."
    )


BUNDLE_LABELS = {
    "draft": "Address counts and title records",
    "extend": "Tax and licensing records",
    "reopen": "Assessed value and private holdings",
    "wave5": "Public land and financing",
    "wave6": "Public sales and rental licenses",
    "wave7": "Complaints and inspections",
    "wave8": "Housing, mail and neighborhoods",
    "motion": "Purchases and resales",
    "review": "Mortgage and resale follow-up",
    "umbrella": "Company and lender connections",
}

if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--site",
        type=Path,
        default=SITE,
        help="built who-owns-philly directory containing index.html",
    )
    try:
        p.add_argument(
            "--study",
            type=Path,
            default=STUDY,
            help="research study directory containing sealed archives",
        )
        args = p.parse_args()
        print(check(args.site, args.study))
    except (OSError, ValueError, KeyError, BadZipFile) as e:
        sys.exit(str(e))
