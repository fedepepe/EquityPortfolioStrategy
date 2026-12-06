import io

import pytest

from equity_strategy.data import universes

WIKIPEDIA_PAGE = """
<html><body>
<table><tr><th>Symbol</th><th>Security</th></tr>
<tr><td>MMM</td><td>3M</td></tr><tr><td>BRK.B</td><td>Berkshire Hathaway</td></tr></table>
<table><tr><th>Date</th><th>Added</th></tr><tr><td>2026-01-01</td><td>XYZ</td></tr></table>
</body></html>
"""


@pytest.fixture
def wikipedia(monkeypatch):
    universes._cached_sp500_tickers.cache_clear()
    requests = []

    def fake_urlopen(request, timeout):
        requests.append(request)
        return io.BytesIO(WIKIPEDIA_PAGE.encode("utf-8"))

    monkeypatch.setattr(universes.urllib.request, "urlopen", fake_urlopen)
    yield requests
    universes._cached_sp500_tickers.cache_clear()


def test_sp500_tickers_are_read_from_the_first_wikipedia_table(wikipedia):
    assert universes.get_tickers("SP500") == ["MMM", "BRK.B"]

    request = wikipedia[0]
    assert request.full_url == universes.SP500_WIKIPEDIA_URL
    assert request.get_header("User-agent") == universes.HTTP_USER_AGENT  # Wikipedia rejects anonymous scripts


@pytest.mark.parametrize("dataset, source", [("SP500", "fetch_sp500_tickers"), ("STOXXE600", "constituents")])
def test_empty_constituent_list_stops_the_caller(monkeypatch, dataset, source):
    monkeypatch.setattr(universes if dataset == "SP500" else universes.stoxx, source, lambda *args: [])

    with pytest.raises(RuntimeError, match=f"No constituents found for {dataset}"):
        universes.get_tickers(dataset)


def test_sp500_list_is_fetched_once_per_process(wikipedia):
    first = universes.get_tickers("SP500")
    first.append("CHANGED")  # callers get their own copy

    assert universes.get_tickers("SP500") == ["MMM", "BRK.B"]
    assert len(wikipedia) == 1
