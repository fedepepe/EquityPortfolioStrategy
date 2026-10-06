import json
import subprocess

import pandas as pd
import pytest

from equity_strategy.data import stoxx

HEADER = ("Creation_Date;Index_Symbol;Index_Name;Index ISIN;Internal_Key;ISIN;RIC;Instrument_Name;Country;"
          "Currency;Exchange;Index Membership;Rank (FINAL);Rank (PREVIOUS);Comment;Rank 2 (FINAL);Rank 2 (PREVIOUS)")
ROWS = [
    "20261001;SXXP;STOXX Europe 600;EU0009658202;546078;;ASML.AS;ASML HLDG;NL;EUR;Euronext Amsterdam;Large;1;1;;;",
    "20261001;SXXP;STOXX Europe 600;EU0009658202;480710;;SIEGn.DE;SIEMENS;DE;EUR;XETRA;Large;8;8;;;",
    "20261001;SXXP;STOXX Europe 600;EU0009658202;408530;;BAYGn.DE;BAYER;DE;EUR;XETRA;Mid;250;240;;;",
    "20261001;SXXP;STOXX Europe 600;EU0009658202;PL30CP;;SPRP.WA;SPYROSOFT;PL;PLN;Warsaw SE;;;;"
    "failed liquidity criteria;;",
]


def _selection_list_csv(path):
    path.write_text("\n".join([HEADER, *ROWS]) + "\n")
    return path


def test_public_list_url_picks_the_latest_list_of_the_index():
    def row(symbol, date):
        return {"symbol": symbol, "slpublic": f"<a href='documents/x/slpublic_{symbol}_{date}.csv'>&nbsp;</a>"}

    response = {"data": json.dumps([row("sxxp", "20260901"), row("sxxp", "20261001"), row("sx5e", "20261101")])}

    url = stoxx._public_list_url(response, "SXXP")

    assert url == "https://www.stoxx.com/documents/x/slpublic_sxxp_20261001.csv"


def test_public_list_url_requires_a_public_list():
    with pytest.raises(RuntimeError):
        stoxx._public_list_url({"data": json.dumps([{"symbol": "sxxp", "slpublic": ""}])}, "SXXP")


def test_index_members_drops_unselected_candidates(tmp_path):
    members = stoxx.index_members(stoxx.read_selection_list(_selection_list_csv(tmp_path / "list.csv")))

    assert list(members["RIC"]) == ["ASML.AS", "SIEGn.DE", "BAYGn.DE"]


@pytest.mark.parametrize("ric, expected", [
    ("ASML.AS", ["ASML.AS"]),
    ("NESN.S", ["NESN.SW"]),
    ("AIBG.I", ["AIBG.IR"]),
    ("INVEb.ST", ["INVE-B.ST", "INVE.ST"]),
    ("SIEGn.DE", ["SIEG.DE", "SIE.DE"]),
    ("VOWG_p.DE", ["VOWG.DE", "VOW.DE"]),
])
def test_rule_candidates(ric, expected):
    assert stoxx.rule_candidates(ric) == expected


@pytest.mark.parametrize("name, other, expected", [
    ("BAYER", "Bayer Aktiengesellschaft", True),
    ("BAYER", "Bayerische Motoren Werke Aktiengesellschaft", False),
    ("MUENCHENER RUECK", "Münchener Rückversicherungs-Gesellschaft", True),
    ("CAP GEMINI", "Capgemini SE", True),
    ("GRP SOCIETE GENERALE", "Societe Generale Societe anonyme", True),
    ("SIEMENS", "Siemens Energy AG", True),
    ("ENI", "Enel SpA", False),
])
def test_names_match(name, other, expected):
    assert stoxx.names_match(name, other) is expected


def test_resolve_yahoo_symbols_uses_rules_then_search_and_keeps_manual_edits(tmp_path, monkeypatch):
    members = stoxx.index_members(stoxx.read_selection_list(_selection_list_csv(tmp_path / "list.csv")))
    mapping_file = tmp_path / "yahoo_symbols.csv"
    pd.DataFrame([{"RIC": "ASML.AS", "Instrument_Name": "ASML HLDG", "Exchange": "Euronext Amsterdam",
                   "Yahoo_Symbol": "ASML-EDITED.AS", "Source": "manual"}]).to_csv(mapping_file, index=False)
    searched = []
    monkeypatch.setattr(stoxx, "_symbols_with_prices", lambda symbols: {"SIE.DE"})
    monkeypatch.setattr(stoxx, "search_yahoo_symbol",
                        lambda name, suffix, exclude: searched.append((name, suffix, exclude)) or "BAYN.DE")

    resolved = stoxx.resolve_yahoo_symbols(members, mapping_file).set_index("RIC")

    assert resolved.loc["ASML.AS", "Yahoo_Symbol"] == "ASML-EDITED.AS"
    assert resolved.loc["SIEGn.DE", ["Yahoo_Symbol", "Source"]].tolist() == ["SIE.DE", "rule"]
    assert resolved.loc["BAYGn.DE", ["Yahoo_Symbol", "Source"]].tolist() == ["BAYN.DE", "search"]
    # the search skips symbols already assigned, whether from the file or by the rules
    assert searched == [("BAYER", "DE", frozenset({"ASML-EDITED.AS", "SIE.DE"}))]

    # a second run reads everything from the file
    monkeypatch.setattr(stoxx, "search_yahoo_symbol", lambda *args: pytest.fail("unexpected search"))
    monkeypatch.setattr(stoxx, "_symbols_with_prices", lambda symbols: pytest.fail("unexpected download"))
    again = stoxx.resolve_yahoo_symbols(members, mapping_file)
    assert again["Yahoo_Symbol"].tolist() == ["ASML-EDITED.AS", "SIE.DE", "BAYN.DE"]


def test_search_yahoo_symbol_skips_excluded_symbols_and_other_exchanges(monkeypatch):
    quotes = [
        {"symbol": "PAH3.F", "quoteType": "EQUITY", "longname": "Porsche Automobil Holding SE"},
        {"symbol": "P911.DE", "quoteType": "EQUITY", "longname": "Dr. Ing. h.c. F. Porsche AG"},
        {"symbol": "PAH3.DE", "quoteType": "EQUITY", "longname": "Porsche Automobil Holding SE"},
    ]
    monkeypatch.setattr(stoxx.yf, "Search", lambda *args, **kwargs: type("Result", (), {"quotes": quotes}))
    monkeypatch.setattr(stoxx, "SEARCH_PAUSE_SECONDS", 0)

    assert stoxx.search_yahoo_symbol("PORSCHE AUTOMOBIL HLDG PREF", "DE") == "P911.DE"
    assert stoxx.search_yahoo_symbol("PORSCHE AUTOMOBIL HLDG PREF", "DE", frozenset({"P911.DE"})) == "PAH3.DE"


def _offline(*args, **kwargs):
    raise subprocess.CalledProcessError(6, "curl", stderr=b"Could not resolve host")


def test_download_selection_list_saves_the_downloaded_file(tmp_path, monkeypatch):
    content = _selection_list_csv(tmp_path / "source.csv").read_bytes()
    monkeypatch.setattr(stoxx, "find_public_selection_list",
                        lambda symbol, cookie_jar: "https://www.stoxx.com/x/slpublic_sxxp_20261001.csv")
    monkeypatch.setattr(stoxx, "_curl", lambda url, cookie_jar: content)

    selection_list = stoxx.download_selection_list("SXXP", tmp_path / "lists")

    assert len(selection_list) == len(ROWS)
    assert (tmp_path / "lists" / "slpublic_sxxp_20261001.csv").read_bytes() == content


def test_download_selection_list_falls_back_to_the_latest_local_copy(tmp_path, monkeypatch):
    _selection_list_csv(tmp_path / "slpublic_sxxp_20260901.csv")
    monkeypatch.setattr(stoxx, "find_public_selection_list", _offline)

    selection_list = stoxx.download_selection_list("SXXP", tmp_path)

    assert len(selection_list) == len(ROWS)


def test_download_selection_list_fails_without_network_or_local_copy(tmp_path, monkeypatch):
    monkeypatch.setattr(stoxx, "find_public_selection_list", _offline)

    with pytest.raises(RuntimeError):
        stoxx.download_selection_list("SXXP", tmp_path)
