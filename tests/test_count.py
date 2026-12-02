from unittest.mock import patch

import httpx2
import pytest

from philly import Philly


DATASET = "Real Estate Tax Balances"
RESOURCE = "Tax Balances by ZIP Code (API)"


@pytest.fixture(scope="module")
def sdk() -> Philly:
    return Philly(cache=False)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("query", "where", "expected_where", "count"),
    [
        ("", None, "1=1", 0),
        ("&where=balance%3E0", None, "balance>0", 48),
        (
            "&where=1%3D1&f=geojson&returnCountOnly=false",
            "zip = '19102'",
            "zip = '19102'",
            1,
        ),
    ],
)
async def test_arcgis_count_request(
    sdk: Philly,
    monkeypatch: pytest.MonkeyPatch,
    query: str,
    where: str | None,
    expected_where: str,
    count: int,
) -> None:
    resource = sdk._resolve_resource(DATASET, RESOURCE)
    url = f"https://example.org/FeatureServer/0/query?outFields=*{query}"
    monkeypatch.setattr(resource, "url", url)

    def handle(request: httpx2.Request) -> httpx2.Response:
        params = request.url.params
        assert params.get_list("f") == ["json"]
        assert params.get_list("returnCountOnly") == ["true"]
        assert params.get_list("where") == [expected_where]
        assert params["outFields"] == "*"
        return httpx2.Response(200, json={"count": count})

    client = httpx2.AsyncClient(transport=httpx2.MockTransport(handle))
    with patch("philly.philly.httpx2.AsyncClient", return_value=client):
        assert await sdk.count(DATASET, RESOURCE, where=where) == count


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("payload", "message"),
    [
        ({"error": {"code": 400, "message": "Invalid query"}}, "Invalid query"),
        ({}, "count"),
        ({"count": False}, "count"),
    ],
)
async def test_arcgis_count_rejects_invalid_response(
    sdk: Philly, payload: dict[str, object], message: str
) -> None:
    transport = httpx2.MockTransport(lambda _: httpx2.Response(200, json=payload))
    with patch(
        "philly.philly.httpx2.AsyncClient",
        return_value=httpx2.AsyncClient(transport=transport),
    ):
        with pytest.raises(ValueError, match=message):
            await sdk.count(DATASET, RESOURCE)
