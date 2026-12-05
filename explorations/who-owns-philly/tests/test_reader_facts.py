"""Negative controls for the reader release gate; no browser, live data or Astro needed."""

import io
from pathlib import Path
from zipfile import ZipFile

import pytest
from check_reader_facts import (
    CHAPTER_HEADINGS,
    METHOD_FOLDS,
    METHODS,
    STUDY,
    Reader,
    check_bars,
    check_copy,
    check_docs,
    check_downloads,
    check_plate,
    check_redirect,
    check_structure,
    public_receipts,
)
from reader_receipts import Receipts, digest, sealed_bundles


def front_page(**sections: str) -> str:
    chapters = []
    for key, title in CHAPTER_HEADINGS.items():
        chapters.append(
            f'<section id="{key}" data-reader-chapter="{key}">'
            + ("<h1>Who owns Philly?</h1>" if key == "ownership" else "")
            + f"<h2>{title}</h2>{sections.get(key, '')}</section>"
        )
        if key == "buyers":
            chapters.append(
                '<details open id="neighborhood-maps"><summary>Atlas</summary></details>'
            )
    return (
        "<article data-reader-story>"
        + "".join(chapters)
        + "</article>"
        + "<aside data-reader-help>Property lookup</aside>"
        + f"<footer data-reader-trust>{sections.get('trust', 'Reporting dates')}</footer>"
        + '<details id="methodology" data-reader-methods><summary>Methods</summary>'
        + "".join(
            f'<details id="{fold}"><summary>Source notes</summary></details>'
            for fold in METHOD_FOLDS
        )
        + sections.get(METHODS, "")
        + "</details>"
    )


def audit(html: str, expected: dict[str, set[str]]) -> dict[str, int]:
    page = Reader(html).root
    return check_copy(page, check_structure(page), expected)


def test_labeled_rows_do_not_share_a_pool_of_allowed_percentages() -> None:
    correct = {"Housing 54.77%", "All private assessments 62.47%"}
    html = '<figure><ul><li>Housing<strong>54.77%</strong><span style="width:54.77%"></span></li><li>All private assessments<strong>62.47%</strong><span style="width:62.47%"></span></li></ul></figure>'
    assert audit(front_page(ownership=html), {"ownership": correct}) == {"ownership": 2}
    check_bars(Reader(html).root, correct)
    with pytest.raises(ValueError, match="Unverified quantitative copy"):
        audit(
            front_page(ownership=html.replace("54.77%", "62.47%")),
            {"ownership": correct},
        )
    with pytest.raises(ValueError, match="Chart width"):
        check_bars(Reader(html.replace("width:54.77%", "width:62.47%")).root, correct)
    with pytest.raises(ValueError, match="bar width"):
        check_bars(Reader(html.replace(' style="width:54.77%"', "")).root, correct)


@pytest.mark.parametrize(
    "extra",
    [
        "<p>Unaccounted: 311 homes.</p>",
        "<p>They own twenty homes.</p>",
        '<img alt="Profit $70,000">',
        '<meta property="og:description" content="Companies owned 88%">',
        '<span aria-label="2025 earnings"></span>',
        "<details><summary>Notes</summary>62.47% of households</details>",
        "<p>Issuer A37</p>",
        "<noscript>Prior share 99%</noscript>",
    ],
)
def test_numbers_without_provenance_fail_even_outside_story(extra: str) -> None:
    with pytest.raises(ValueError, match="Unverified quantitative copy"):
        audit(front_page() + extra, {})


def test_chapters_require_their_own_claims_and_visible_bodies() -> None:
    row = "Housing 54.77%"
    expected = {"ownership": {row}}
    html = front_page(ownership=f'<p>{row}</p><a href="sources/W8_311.md">Records</a>')
    assert audit(html, expected) == {"ownership": 1}
    for change, error in (
        (front_page(buyers=row), "Unverified quantitative copy in #buyers"),
        (front_page(ownership=f"<p hidden>{row}</p>"), "Missing reviewed claim"),
        (front_page(ownership=f'<img alt="{row}">'), "Missing reviewed claim"),
        (front_page(ownership=f"<p>{row}</p><p>{row}</p>"), "Duplicate reviewed claim"),
        (html + "<article data-reader-story></article>", "exactly one"),
        (
            html.replace('data-reader-chapter="buyers"', 'data-lost="buyers"'),
            "Missing, duplicated or unordered",
        ),
        (html.replace('id="buyers"', 'hidden id="buyers"'), "hidden chapter"),
        (
            html.replace('id="buyers"', 'style="display:none" id="buyers"'),
            "hidden chapter",
        ),
        (
            html.replace(
                "<article data-reader-story>", "<details><article data-reader-story>"
            ).replace("</article>", "</article></details>"),
            "visible story",
        ),
        (
            html.replace("<h2>Can you find", '<h2 aria-hidden="true">Can you find'),
            "Hidden headline",
        ),
        (
            html.replace("<h2>Can you find", "<p>Can you find").replace(
                "LLC?</h2>", "LLC?</p>"
            ),
            "headline",
        ),
        (html.replace("data-reader-methods", "data-reader-methods open"), "disclosure"),
        (
            html.replace('<details id="reproduce">', '<details open id="reproduce">'),
            "disclosure",
        ),
        (html.replace('id="buyers"', 'id="ownership"'), "Duplicate HTML id"),
    ):
        with pytest.raises(ValueError, match=error):
            audit(change, expected)


def test_trust_and_methods_do_not_supply_a_page_wide_allowlist() -> None:
    row = "Code citations: through March 31, 2026"
    note = "We matched the two deeds"
    expected = {"trust": {row}, METHODS: {note}}
    notes = f"<details><summary>Technical notes</summary><p>{note}</p></details>"
    assert audit(front_page(trust=row, methodology=notes), expected) == {
        "trust": 2,
        METHODS: 1,
    }
    for html in (
        front_page(trust=note, methodology=row),
        front_page(buyers=note, trust=row),
        front_page(trust=row.replace("2026", "2027"), methodology=notes),
    ):
        with pytest.raises(ValueError, match="Unverified quantitative copy"):
            audit(html, expected)


def test_map_plate_binds_caption_and_links_to_the_right_image() -> None:
    base = "https://example.invalid/philly/explorations/who-owns-philly/"
    claim = "We ranked 87 tracts"
    src = "methodology/figures/money-tracts.svg"
    table = "money-in-motion/tables/motion-tracts.csv"
    html = f'<figure><figcaption>{claim}.</figcaption><img src="{src}" alt="Ranked census tracts"><a href="{table}">Tract table</a><a href="{src}">Full map</a></figure>'

    def plate(body: str) -> None:
        check_plate(
            Reader(body).root,
            "housing-map",
            "money-tracts.svg",
            "motion-tracts.csv",
            ("Ranked census tracts",),
            base,
            claim,
        )

    plate(html)
    for changed, reason in (
        (html.replace("87", "15"), "uncaptioned"),
        (html.replace("<figcaption>", "<figcaption hidden>"), "uncaptioned"),
        (
            html.replace(
                f"<figcaption>{claim}.</figcaption>",
                f"<figcaption>Map</figcaption><p>{claim}.</p>",
            ),
            "uncaptioned",
        ),
        (
            html.replace(
                f'src="{src}"', 'src="methodology/figures/money-platforms.svg"'
            ),
            "figure",
        ),
        (html.replace("Ranked census tracts", "All neighborhoods"), "image"),
        (html.replace(table, "money-in-motion/tables/no-such.csv"), "source links"),
    ):
        with pytest.raises(ValueError, match=reason):
            plate(changed)


def test_redirect_requires_refresh_and_visible_link_to_the_same_anchor() -> None:
    canonical = "https://example.invalid/philly/explorations/who-owns-philly/"
    html = f'<html><head><link rel="canonical" href="{canonical}"><meta http-equiv="refresh" content="0;url=../#buyers"></head><body><a href="../#buyers">Read about buyers</a></body></html>'
    check_redirect(html, "money-in-motion", canonical)
    for changed, reason in (
        (html.replace("url=../#buyers", "url=../#residents"), "redirect target"),
        (
            html.replace("url=../#buyers", "url=https://elsewhere.invalid/#buyers"),
            "redirect target",
        ),
        (html.replace('href="../#buyers"', 'href="../#financing"'), "fallback link"),
        (html.replace("<a href=", "<a hidden href="), "fallback link"),
        (
            html.replace(
                "</body>", "<article data-reader-story>Old story</article></body>"
            ),
            "static alias",
        ),
        (html.replace("Read about buyers", "Now 90%"), "Unverified quantitative copy"),
    ):
        with pytest.raises(ValueError, match=reason):
            check_redirect(changed, "money-in-motion", canonical)


def bundle(**members: bytes) -> bytes:
    b = io.BytesIO()
    with ZipFile(b, "w") as z:
        for name, body in members.items():
            z.writestr(name, body)
    return b.getvalue()


def member_fixture(name: str, content: bytes) -> Receipts:
    return Receipts(
        {
            "wave8": bundle(
                **{
                    name: content,
                    "evidence/wave8-manifest.sha256": f"{digest(content)}  {name}\n".encode(),
                }
            )
        }
    )


def test_read_the_exact_checked_member_not_just_a_local_artifact(
    tmp_path: Path,
) -> None:
    name = "evidence/w8-site.json"
    actual = b'{"verified":true}\n'
    s = member_fixture(name, actual)
    path = tmp_path / name
    path.parent.mkdir()
    path.write_bytes(actual)
    assert s.member("wave8", name) == actual
    members: dict[str, dict[str, bytes]] = {}
    for public, (key, member) in public_receipts().items():
        content = actual if name == public else member.encode()
        output = tmp_path / public
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_bytes(content)
        members.setdefault(key, {})[member] = content
    archives = Receipts(
        {
            key: bundle(
                **entries,
                **{
                    f"evidence/{key}-manifest.sha256": "".join(
                        f"{digest(body)}  {path}\n" for path, body in entries.items()
                    ).encode()
                },
            )
            for key, entries in members.items()
        }
    )
    assert check_downloads(tmp_path, archives) == 35
    summary = "capital-pipelines/records/umbrella-governors.json"
    (tmp_path / summary).write_bytes(b"public totals")
    pins = {summary: digest(b"public totals")}
    assert check_downloads(tmp_path, archives, public_summaries=pins) == 35
    (tmp_path / summary).write_bytes(b"unreviewed replacement")
    with pytest.raises(ValueError, match="differs from the reviewed public edition"):
        check_downloads(tmp_path, archives, public_summaries=pins)
    path.write_text('{"verified":false}')
    with pytest.raises(ValueError, match="Published attachment differs"):
        check_downloads(tmp_path, archives)
    (tmp_path / "methodology/figures/money-tracts.svg").unlink()
    with pytest.raises(ValueError, match="missing=.*money-tracts.svg"):
        check_downloads(tmp_path, archives)
    wrong = Receipts(
        {
            "wave8": bundle(
                **{
                    name: actual,
                    "evidence/wave8-manifest.sha256": f"{'a' * 64}  {name}\n".encode(),
                }
            )
        }
    )
    with pytest.raises(ValueError, match="Member checksum mismatch"):
        wrong.member("wave8", name)


def test_replacing_both_archive_and_local_seal_cannot_create_a_release(
    tmp_path: Path,
) -> None:
    evidence = tmp_path / "evidence"
    evidence.mkdir()
    (tmp_path / "some.zip").write_bytes(b"not the reviewed bundle")
    (evidence / "wave8-bundle.sha256").write_text(
        f"{digest((tmp_path / 'some.zip').read_bytes())}  some.zip\n"
    )
    with pytest.raises(ValueError, match="bundle checksum inventory"):
        sealed_bundles(tmp_path)


def test_separate_new_paragraph_or_link_label_in_editorial_docs_is_checked(
    tmp_path: Path,
) -> None:
    repo = tmp_path
    study = repo / "explorations/who-owns-philly"
    (study / "docs").mkdir(parents=True)
    for name in ("README.md", "PROJECT.md", "METHODOLOGY.md"):
        (study / "docs" / name).write_text("Review [Source](sources/W8_SECTORS.md).")
    archived = b"original map edition"
    (study / "README.md").write_bytes(archived)
    s = member_fixture("README.md", archived)
    (repo / "README.md").write_text(
        "Intro\n\n[Who owns Philly?](study/)\n\n## Unrelated library docs\nVersion 123"
    )
    check_docs(study, repo, s)
    (study / "docs/README.md").write_text("See [profit of 102k](sources/W8_SECTORS.md)")
    with pytest.raises(ValueError, match="102k"):
        check_docs(study, repo, s)
    (study / "docs/README.md").write_text("Read the study.")
    (repo / "README.md").write_text(
        "[Who owns Philly?](study/)\n\n99% of land.\n\n## Product\n"
    )
    with pytest.raises(ValueError, match="99% of land"):
        check_docs(study, repo, s)


def test_real_receipt_selectors_if_archives_installed() -> None:
    from reader_receipts import (
        buyer_facts,
        core_facts,
        map_facts,
        plate_facts,
        residents_facts,
        transparency_facts,
    )

    if not (STUDY / "data/out/drafts").exists():
        pytest.skip(
            "Release archives are local; the standalone release gate requires them"
        )
    s = Receipts(sealed_bundles(STUDY))
    f = (
        core_facts(s)
        | buyer_facts(s)
        | residents_facts(s)
        | transparency_facts(s)
        | map_facts(s)
        | plate_facts(s)
    )
    assert (
        "{housing_selected}/{housing_ranked} {rad_accounts}/{rad_tracts} {sfr_companies} {sfr_accounts}/{sfr_tracts}".format_map(
            f
        )
        == "15/87 131/60 Seven 105/55"
    )
    assert (
        "{addr_pct:.2f} {housing_pct:.2f} {ex_pct:.2f} {all_pct:.2f}".format_map(f)
        == "37.46 54.77 59.98 62.47"
    )
    assert (
        "{foreign} {outside} {licensed_pct:.2f} {company2025:.2f} {company2026:.2f}".format_map(
            f
        )
        == "13 79018 35.65 28.11 27.44"
    )
    assert (
        "{decile} {ticket_pct:.1f} {account_pct:.1f} {cite_pct:.2f} {single_pct:.2f} {tract_overlap}".format_map(
            f
        )
        == "tenth 40.6 22.7 28.43 26.09 11"
    )
    assert (
        "{median180} {median365} {lhome} {toorak} {no_permit_pct:.0f}%".format_map(f)
        == "70000 102000 49 189 89%"
    )
    assert "{report_law_effective} / {report_due}".format_map(f) == (
        "November 1, 2026 / December 31, 2027"
    )
    # Direct rounding, not 35.65 -> 35.7. The numerator counts assessment accounts,
    # not tenants. The tenure/cost-only ranking is not the main purchase ranking.
    assert (
        "{licensed}/{licenses} {licensed_pct:.1f} {tract_n} {tract_pct:.1f}".format_map(
            f
        )
        == "30745/86242 35.6 15 33.9"
    )
    assert (
        "{no_permit}/{pairs365} {kiavi_mortgages}/{kiavi_borrowers}".format_map(f)
        == "1870/2093 1642/926"
    )
    assert (
        "{closure_top:.1f}/{closure_single:.1f} {ttk}/{resales_in_window} {date_matches} {example_before}/{example_tickets}".format_map(
            f
        )
        == "87.2/87.7 40/49 14 19/20"
    )
