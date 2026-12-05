"""Read the edition, not the checkout. No extraction, database access, or network."""

import csv
import gzip
import io
import json
import re
from datetime import date
from decimal import Decimal
from hashlib import sha256
from pathlib import Path
from xml.etree import ElementTree
from zipfile import ZipFile

# Independent anchor over the *names and exact bytes* of the outer receipts, so
# updating both a bundle and its local digest is not a verification shortcut.
BUNDLE_SET = "56463ebb2dcdcebeec85b9425e907c9bc52858209f4e990ffec03b8c6c43611f"


def digest(data: bytes) -> str:
    return sha256(data).hexdigest()


def sealed_bundles(root: Path) -> dict[str, bytes]:
    manifests = {
        p.name: p.read_bytes()
        for p in sorted((root / "evidence").glob("*-bundle.sha256"))
    }
    if (
        digest(b"".join(k.encode() + b"\0" + v for k, v in manifests.items()))
        != BUNDLE_SET
    ):
        raise ValueError("Unexpected bundle checksum inventory")
    result = {}
    for name, manifest in manifests.items():
        expected, relpath = manifest.decode().strip().split("  ")
        body = (root / relpath).read_bytes()
        if digest(body) != expected:
            raise ValueError(f"Bundle checksum mismatch: {relpath}")
        result[name.removesuffix("-bundle.sha256")] = body
    return result


class Receipts:
    def __init__(self, bundles: dict[str, bytes]) -> None:
        self.bundles = bundles
        self.used: set[str] = set()

    def member(self, bundle: str, path: str) -> bytes:
        inventory = "draft-evidence" if bundle == "draft" else f"{bundle}-manifest"
        with ZipFile(io.BytesIO(self.bundles[bundle])) as z:
            if len(set(z.namelist())) != len(z.namelist()):
                raise ValueError(f"Duplicate ZIP entry: {bundle}")
            data = z.read(path)
            lines = z.read(f"evidence/{inventory}.sha256").decode().splitlines()
        if [s for s in lines if s.endswith(f"  {path}")] != [f"{digest(data)}  {path}"]:
            raise ValueError(f"Member checksum mismatch: {bundle}:{path}")
        self.used.add(f"{bundle}:{path}")
        return data

    def json(self, bundle: str, name: str) -> dict:
        data = self.member(bundle, f"evidence/{name}")
        return json.loads(gzip.decompress(data) if name.endswith(".gz") else data)

    def csv(self, bundle: str, name: str) -> list[dict[str, str]]:
        return list(
            csv.DictReader(
                io.StringIO(self.member(bundle, f"evidence/{name}").decode()),
                delimiter="\t" if name.endswith(".tsv") else ",",
            )
        )


def unique[T](rows: list[dict[str, T]], **criteria: object) -> dict[str, T]:
    matches = [r for r in rows if all(r[k] == v for k, v in criteria.items())]
    if len(matches) != 1:
        raise ValueError(
            f"Expected exactly one receipt row for {criteria}; found {len(matches)}"
        )
    return matches[0]


def written_date(iso: str) -> str:
    day = date.fromisoformat(iso[:10])
    return f"{day:%B} {day.day}, {day.year}"


def sealed_date(s: Receipts, bundle: str, note: str, pattern: str) -> str:
    # Use the frozen statutory/source review, not an unrelated occurrence of the date.
    m = re.search(pattern, s.member(bundle, f"docs/sources/{note}.md").decode())
    if not m:
        raise ValueError(f"Missing reviewed date in {note}")
    return m[1]


def pct(n: int, d: int) -> Decimal:
    return Decimal(n) * 100 / d


type Facts = dict[str, int | Decimal | str]


def core_facts(s: Receipts) -> Facts:
    study = s.json("wave8", "w8-sectors.json")
    groups = s.json("draft", "close-distribution.json")
    sql = s.member("draft", "src/who_owns_philly/sql/draft_distribution.sql").decode()
    rule = re.search(r"\((\d+)\*groups\+99\)/100\) AS top_20_groups", sql)
    scattered = re.search(
        r"sum\(sites>=(\d+) AND mapped_locations>=(\d+)\) AS scattered_groups", sql
    )
    if not rule or not scattered:
        raise ValueError("Cannot establish cutoffs for address ranking")
    unit = int(rule[1])
    a = unique(study["within_sector"], slice_id="all")
    h = unique(study["within_sector"], slice_id="housing")
    x = unique(study["within_sector"], slice_id="without-top-100-sites")
    # Check the independent address-fifth table, not the address count of the value fifth.
    if (groups["top_20_pairs"], groups["owner_address_pairs"]) != (
        study["address_fifth"]["pairs"],
        study["address_fifth"]["all_pairs"],
    ):
        raise ValueError("Address fifths do not reconcile")
    if not (
        2 * groups["top_20_pairs"] < groups["owner_address_pairs"]
        and 2 * h["top_dollars"] > h["dollars"]
    ):
        raise ValueError(
            "Address and housing-value majority comparisons no longer hold"
        )
    for row in [a, h, x]:
        if row["top_groups"] != (row["groups"] * unit + 99) // 100:
            raise ValueError("Dollar ranking has a different cutoff")
    values = s.json("reopen", "reopen-values.json.gz")
    close = s.json("draft", "close-healthy-homes.json")
    inputs = values["sources"]["bulk_and_edition"]
    (opa_file,) = (Path(p) for p in inputs if Path(p).name == "opa.csv")
    (rental_file,) = (
        Path(p)
        for p in close["sources"]["official_csv"]
        if Path(p).name == "rental.csv"
    )
    collected = written_date(opa_file.parent.name.split("T")[0])
    if inputs[opa_file.as_posix()]["sha256"] != close["sources"]["opa_input"][
        "sha256"
    ] or collected != written_date(rental_file.parent.name.split("T")[0]):
        raise ValueError("Property and rental snapshot sources do not reconcile")
    history = unique(values["history"]["crosswalk_to_current"], yr=2027)
    geo = s.json("wave8", "w8-geography.json")["totals"]
    if (
        history["matched_accounts"] != history["same_market"]
        or geo["known_dollars"] + geo["current_only_dollars"] != a["dollars"]
    ):
        raise ValueError("Cannot reconcile file values with the annual history")
    return {
        "roll_collected": collected,
        "history_year": history["yr"],
        "unmatched_private": {4: "Four"}[geo["unknown_value_accounts"]],
        "rank_pct": unit,
        "min_sites": {5: "five"}[int(scattered[1])],
        "min_locations": {5: "five"}[int(scattered[2])],
        "addr_pct": pct(groups["top_20_pairs"], groups["owner_address_pairs"]),
        "addr_top": groups["top_20_pairs"],
        "addr_all": groups["owner_address_pairs"],
        "all_pct": pct(a["top_dollars"], a["dollars"]),
        "all_top_bn": Decimal(a["top_dollars"]) / 10**9,
        "all_bn": Decimal(a["dollars"]) / 10**9,
        "quintile": {5: "fifth"}[100 // unit],
        "pareto": 100 - unit,
        "housing_pct": pct(h["top_dollars"], h["dollars"]),
        "housing_top_bn": Decimal(h["top_dollars"]) / 10**9,
        "opa_updated": written_date(values["sources"]["opa_last_modified_utc"]),
        "valuation_start": sealed_date(
            s,
            "reopen",
            "REOPEN_VALUES",
            r"the 2027 values in June 2026 for effect \*\*([A-Za-z]+ \d+, \d{4})\*\*",
        ),
        "ex_pct": pct(x["top_dollars"], x["dollars"]),
        "excluded": unique(study["exclude_sites"], target=100)["removed_sites"],
    }


def buyer_facts(s: Receipts) -> Facts:
    study = s.json("motion", "motion-comparison.json")
    f: Facts = {}
    for year in (2015, 2025, 2026):
        r = unique(study["periods"], year=year)
        through = date.fromisoformat(r["through"])
        classes = r["by_class"]
        n = classes["large_scattered_corporate"] + classes["small_corporate"]
        total = sum(classes.values())
        f.update(
            {
                f"year{year}": through.year,
                f"company{year}": pct(n, total),
                f"count{year}": n,
                f"total{year}": total,
            }
        )
        if through.year != year or through.month != 10 or through.day != 16:
            raise ValueError(f"Purchase comparison window changed for {year}")
        # periods[] groups by recording year, ending on this partial calendar day.
        # This is not a rolling year or the full annual tabulation.
        f["start"] = f"{through.replace(month=1, day=1):%B} 1"
        f["cutoff"] = through.strftime("%B %d")
    p15, p25, p26 = (
        unique(study["periods"], year=y)["confirmed_company_pct"]
        for y in [2015, 2025, 2026]
    )
    if not (p15 < min(p25, p26) and min(p25, p26) > 25):
        raise ValueError(
            "The comparison to a decade earlier or a quarter of purchases is not supported"
        )
    financing = study["same_price_and_year_mix"]["all_checked"]
    for label in ("company", "individual"):
        r = financing[label]
        f[f"unmatched_{label}"] = pct(r["no_parcel_mortgage"], r["eligible_purchases"])
    window = re.search(
        r"(\d+) recording days either side",
        s.json("motion", "motion-purchases.json")["primary_window"],
    )
    if not window:
        raise ValueError("Mortgage window not established")
    f["window"] = window[1]
    mail = s.csv("motion", "motion-origins.csv")
    outside = [r for r in mail if r["city_boundary"] == "outside"]
    total = sum(int(r["licensed_accounts"]) for r in mail)
    licensed = sum(int(r["licensed_accounts"]) for r in outside)
    licensed_roll = s.json("wave8", "w8-geography-extended.json")["residential"][
        "totals"
    ]["checked_active_dwelling"]
    if (licensed, total) != (
        licensed_roll["outside_philadelphia_accounts"],
        licensed_roll["accounts"],
    ):
        raise ValueError("Licensed mail counts differ between the two editions")
    if 3 * licensed <= total:
        raise ValueError("Licensed account share is not more than a third")
    f.update(
        foreign=sum(
            int(r["accounts"])
            for r in outside
            if r["destination"].startswith("Foreign: ")
        ),
        outside=sum(int(r["accounts"]) for r in outside),
        licensed=licensed,
        licenses=total,
        licensed_pct=pct(licensed, total),
    )
    resale_study = s.json("motion", "motion-flips.json")
    flips = resale_study["totals"]
    f["resale_start"] = date.fromisoformat(
        resale_study["period"]["both_recordings_from"]
    ).year
    f["resale_end"] = date.fromisoformat(resale_study["period"]["through"]).strftime(
        "%B %d, %Y"
    )
    for days in (180, 365):
        r = unique(flips, window_days=days)
        f.update(
            {
                f"days{days}": r["window_days"],
                f"median{days}": int(r["median_gross_spread_usd"]),
                f"pairs{days}": r["pairs"],
            }
        )
    pipeline = s.json("umbrella", "umbrella-assignments.json")
    f["assign_start"] = date.fromisoformat(pipeline["period"][0]).year
    f["assign_end"] = date.fromisoformat(pipeline["period"][1]).strftime("%B %d, %Y")
    kiavi = unique(pipeline["origins"], org="KIAVI FUNDING INC")
    f["kiavi_mortgages"], f["kiavi_borrowers"] = (
        kiavi["documents"],
        kiavi["borrower_labels"],
    )
    if not (100 <= kiavi["borrower_labels"] < 1000):
        raise ValueError("Cannot describe the company borrower labels as hundreds")
    no_permit = unique(
        resale_study["permit_comparison"],
        basis="recorded",
        window_days=365,
        result="no matched record",
    )["pairs"]
    f["no_permit"] = no_permit
    permit_pct = pct(no_permit, unique(flips, window_days=365)["pairs"])
    if permit_pct <= 50:
        raise ValueError("Most year-window resales did not lack a permit match")
    f["no_permit_pct"] = permit_pct
    tracts = s.json("motion", "motion-tracts.json")
    ids = tracts["ranking"]["sensitivity_top15"]["tenure_and_cost_only"]
    if len(ids) != len(set(ids)):
        raise ValueError("Duplicate tract in tenure and cost cohort")
    rows = [unique(tracts["tracts"], geoid=k)["purchases"]["2020_2024"] for k in ids]
    f["tract_n"] = len(rows)
    f["tract_pct"] = pct(
        sum(r["corporate"] for r in rows), sum(r["purchases"] for r in rows)
    )
    f["tract_start"], f["tract_end"] = tracts["household_estimate_periods"][1].split(
        " to "
    )
    assignments = pipeline["assignee_spellings"]
    f["lhome"] = sum(
        r["recordings"]
        for r in assignments
        if r["org"] == "KIAVI FUNDING INC"
        and r["recorded_assignee_roster"].startswith("LHOME MORTGAGE TRUST ")
    )
    f["toorak"] = unique(
        assignments,
        org="COMMERCIAL LENDER LLC",
        recorded_assignee_roster="TOORAK CAPITAL PARTNERS LLC",
    )["recordings"]
    return f


def residents_facts(s: Receipts) -> Facts:
    hold = s.json("wave7", "w7-holdout.json")
    full = [
        r
        for r in hold["rows"]
        if r["population"] == "all residential" and r["rank_2024_by"] == "count"
    ]
    top, rest = (unique(full, segment=label) for label in ("top", "rest"))
    if top["weight_scale"] != rest["weight_scale"]:
        raise ValueError("Incompatible holdout weights")
    membership = top["membership_before_restrictions"]
    total = Decimal(membership["exposed"])
    top_fraction = (total - Decimal(str(membership["retained_equivalent"]))) / total
    tickets = top["full_weight_units"]["tickets_2025"]
    accounts = top["full_weight_units"]["accounts"]
    cite = unique(
        s.csv("wave7", "w7-funnel-rates.csv"),
        basis="postdeed",
        days="90",
        grain="public call",
        band="top",
        support="paired",
        measure="issued",
    )
    rates = [Decimal(cite[k]) for k in ("scattered_per100", "single_per100")]
    if not all(25 < value < 30 for value in rates):
        raise ValueError("Citation rates are not just over a quarter")
    homes = s.json("wave6", "w6-homestead.json.gz")
    table = homes["current"]["license_states"]
    matched = unique(
        [dict(zip(table["fields"], r, strict=True)) for r in table["rows"]],
        cohort="all",
        positive=True,
        license_state="checked active",
    )
    table = homes["time_checks"]["strongest_checks"]
    tight = [
        r
        for row in table["rows"]
        if (r := dict(zip(table["fields"], row, strict=True)))["cohort"]
        == "SF dated No"
        and all(
            r[k]
            for k in ("latest_corroborated", "sole_title_licensee", "recorded_first")
        )
    ]
    sales = s.json("wave6", "w6-land.json")
    select_year = re.search(r"^(\d{4}) linked requests", hold["selection"])
    test_year = re.search(r"^Calendar (\d{4})\.", hold["evaluation"])
    if not select_year or not test_year:
        raise ValueError("Cannot establish holdout calendar")
    closed = s.csv("wave7", "w7-closure-comparisons.tsv")
    timing = [
        unique(
            closed,
            selection="five per arm",
            model="tract/category",
            sample="timed closed",
            arm=arm,
        )
        for arm in ("top", "single")
    ]
    window = s.json("wave7", "w7-anatomy.json")["window"].split()
    period = unique(
        s.json("review", "review-resales.json")["source_date_check"], source="citations"
    )
    cases = s.json("wave7", "w7-cases.json")["case_metrics"]
    example = unique(cases["selection"], token="R3")
    before = unique(
        cases["timing"],
        token="R3",
        measure="ticket",
        timing="earlier than strict incoming",
    )
    return {
        "example_tickets": example["tickets"],
        "example_before": before["n"],
        "citations_end": written_date(period["last_date"]),
        "closure_top": Decimal(timing[0]["close_p50_days"]),
        "closure_single": Decimal(timing[1]["close_p50_days"]),
        "min_per_arm_word": {"5": "five"}[timing[0]["min_positive_rows_each"]],
        "ticket_start": written_date(window[0]),
        "ticket_end": written_date(window[2]),
        "select_year": select_year[1],
        "test_year": test_year[1],
        "top_pct": top_fraction * 100,
        "decile": {Decimal(10): "tenth"}[1 / top_fraction],
        "ticket_pct": pct(tickets, tickets + rest["full_weight_units"]["tickets_2025"]),
        "account_pct": pct(accounts, accounts + rest["full_weight_units"]["accounts"]),
        "cite_fraction": "quarter",
        "cite_days": cite["days"],
        "cite_pct": Decimal(cite["scattered_per100"]),
        "single_pct": Decimal(cite["single_per100"]),
        "overlap": matched["accounts"],
        "date_matches": sum(r["accounts"] for r in tight),
        "homestead_ten": {10: "Ten"}[
            sum(r["accounts"] for r in tight if r["deed_cautions_cleared"])
        ],
        "ttk": sales["register_sensitivity"]["exact_signed_day"],
        "resales": sales["citywide"]["resales"],
        "resales_in_window": sales["register_sensitivity"][
            "sales_within_register_span"
        ],
    }


def transparency_facts(s: Receipts) -> Facts:
    governors = s.json("umbrella", "umbrella-governors.json")
    state = governors["annual_report_inventory"]["annual_reports"]
    years = sorted(
        r["report_year"]
        for r in state
        if r["reports_examined"] == 0 and r["status"].startswith("no separate dated")
    )
    if len(years) != 2:
        raise ValueError("Annual report access finding differs")
    roles = s.json("wave8", "w8-roles.json")
    if (
        roles["rates"]["affirmative_numerator"] != 0
        or roles["fincen"]["public_registry"]
        or not roles["fincen"]["domestic_exemption_first_effective"]
    ):
        raise ValueError("Ultimate-owner or access finding differs")
    licensing = s.json("umbrella", "umbrella-licenses.json")["application_disclosure"]
    loans = s.json("umbrella", "umbrella-assignments.json")["strict"]
    if (
        licensing["agent_designation_present_in_current_bulk"]
        or licensing["equity_percent_in_current_bulk"]
        or licensing["disclosure_branch_in_current_bulk"]
        or loans["original_documents_confirmed_assigned"]
        or loans["original_principal_usd"] is not None
    ):
        raise ValueError("Licensing disclosure or assigned-loan coverage changed")
    return {
        "report_law_effective": sealed_date(
            s,
            "umbrella",
            "UMBRELLA_LICENSES",
            r"took effect \*\*([A-Za-z]+ \d+, \d{4})\*\* \(§3\)",
        ),
        "report_due": sealed_date(
            s,
            "umbrella",
            "UMBRELLA_LICENSES",
            r"The first report is due by ([A-Za-z]+ \d+, \d{4})\.",
        ),
        "titles": roles["rates"]["tested_title_denominator"],
        "signed": {2: "Two"}[
            sum(
                len(r["kentucky_signed_reports"])
                for r in roles["candidates"]
                if r["kentucky_signed_reports"]
            )
        ],
        "pa_snapshot": written_date(governors["registry"]["observed_release_utc"]),
        "pa1": years[0],
        "pa2": years[1],
        "exemption": date.fromisoformat(
            roles["fincen"]["domestic_exemption_first_effective"]
        ).strftime("%B %d, %Y"),
    }


def plate_facts(s: Receipts) -> Facts:
    # This plate uses the MAIN ranking, not the tenure/cost-only sensitivity
    # used for the nearby purchase-share sentence. Reconcile the actual cohort.
    tracts = s.json("motion", "motion-tracts.json")
    selected = tracts["ranking"]["top15"]
    ranked = sorted(
        (r for r in tracts["tracts"] if r["ranking"]["ranks"]),
        key=lambda r: r["ranking"]["ranks"]["main"],
    )
    if (
        len(ranked) != tracts["ranking"]["eligible"]
        or selected != [r["geoid"] for r in ranked[: len(selected)]]
        or not all(
            r["change"]["owners_pct"]["value"] < 0
            and r["change"]["median_gross_rent_2024_dollars"]["value"] > 0
            and r["city"]["assessed_change_pct"] > 0
            for r in ranked
        )
    ):
        raise ValueError("Main map ranking does not support the housing caption")
    old, new = tracts["household_estimate_periods"]
    tax = re.search(
        r"strictly positive assessment in every tax year from (\d{4}) through (\d{4})",
        s.member("motion", "docs/sources/MOTION_TRACTS.md").decode(),
    )
    platforms = s.json("motion", "motion-origins-platforms.json")
    edition = re.fullmatch(
        r"private OPA ([\d-]+); RTT through ([\d-]+) complete-day screen",
        platforms["edition"],
    )
    if not tax or not edition:
        raise ValueError("Cannot establish map dates")
    f: Facts = {
        "housing_ranked": len(ranked),
        "housing_selected": len(selected),
        "tract_overlap": len(
            set(selected).intersection(
                tracts["ranking"]["sensitivity_top15"]["tenure_and_cost_only"]
            )
        ),
        "survey_old": old,
        "survey_new": new,
        "tax_start": tax[1],
        "tax_end": tax[2],
        "roll_snapshot": written_date(edition[1]),
        "deed_snapshot": written_date(edition[2]),
    }
    for i, r in enumerate(ranked[:3], 1):
        f[f"map_area{i}"] = r["city"]["majority_neighborhood"]["name"]
    # Direct title and separately held titles with a shared member are distinct.
    # The public map table counts assessment accounts, not deeds or dwelling units.
    parcels = s.csv("motion", "motion-origins-platform-tracts.csv")
    for prefix, key in (("rad", "rad-direct"), ("sfr", "sfr3-member")):
        series = unique(platforms["series"], series_id=key)
        rows = [r for r in parcels if r["series_id"] == key]
        total = sum(int(r["accounts"]) for r in rows)
        ids = {r["tract_geoid"] for r in rows}
        if (
            not all(ids)
            or len(rows) != len(ids)
            or total != series["accounts"]
            or len(ids) != series["tracts_with_confirmed_accounts"]
        ):
            raise ValueError(f"Map does not reconcile for {key}")
        f[prefix + "_accounts"], f[prefix + "_tracts"] = total, len(ids)
    companies = platforms["sfr3_companies"]
    if sum(r["accounts"] for r in companies) != f["sfr_accounts"]:
        raise ValueError("SFR3 title counts do not reconcile")
    f["sfr_companies"] = {7: "Seven"}[len({r["filed_company"] for r in companies})]
    svg = ElementTree.fromstring(s.member("motion", "docs/money-platforms.svg"))
    legend = [
        n.text
        for n in svg.findall(".//{*}text")
        if n.text and re.fullmatch(r"\d+ (?:to \d+|or more) accounts", n.text)
    ]
    f["bucket_low"], f["bucket_middle"], f["bucket_high"] = legend
    return f


def map_facts(s: Receipts) -> Facts:
    data = s.json("wave8", "w8-evictions.json")
    geo = data["geography"]
    places = s.json("wave8", "w8-geography.json")["ranking"]
    version = re.search(
        r"Eviction Tracking System: Version (\d+\.\d+)\. Princeton: Princeton University, (\d+)\.",
        data["ets_citation"],
    )
    credit = re.search(
        r"Robert Cheetham / OpenDataPhilly, (CC BY \d+\.\d+)",
        s.json("wave8", "w8-site.json")["mail"]["note"],
    )
    if not version or not credit or places["top15"][0] != "university-city":
        raise ValueError("Map credit or leading area changed")
    return {
        "ranked": places["eligible"],
        "filed": geo["city_filings"],
        "placed": sum(r["filings"] for r in geo["tracts"].values()),
        "from_month": date.fromisoformat(geo["period_start"]).strftime("%B %Y"),
        "to_month": date.fromisoformat(geo["period_end"]).strftime("%B %Y"),
        "ets": version[1],
        "ets_year": version[2],
        "license": credit[1],
        "tract_year": geo["area_type"].split()[0],
    }
