"""STOXX index constituents from the public selection lists on stoxx.com.

STOXX publishes a monthly selection list per index; the file with prefix ``slpublic`` is
freely accessible. It lists the index members (rows with an ``Index Membership``) and the
candidates that did not make it, identified by Reuters instrument codes (RICs). The list of a
review month can come without members marked; the previous list is then used.

RICs often differ from Yahoo Finance symbols (``SIEGn.DE`` is ``SIE.DE``, ``TTEF.PA`` is
``TTE.PA``), so each RIC is resolved once and the result is cached in a CSV file that can be
edited by hand to fix or complete the mapping:

1. mechanical rules (exchange suffix, share-class markers), validated against Yahoo prices;
2. otherwise a Yahoo search by company name, restricted to the same exchange and accepted
   only if the names match.
"""
import datetime as dt
import json
import logging
import re
import subprocess
import tempfile
import time
import unicodedata
from functools import cache
from pathlib import Path

import pandas as pd
import yfinance as yf

logger = logging.getLogger(__name__)

STOXX_URL = "https://www.stoxx.com"
SELECTION_LISTS_PAGE = f"{STOXX_URL}/selection-lists"
_PORTLET = "STOXXNewSelectionlistportlet_WAR_STOXXNewSelectionlistportlet"
SELECTION_LISTS_API = (f"{STOXX_URL}/web/stoxxcom/selection-lists?p_p_id={_PORTLET}&p_p_lifecycle=2"
                       "&p_p_state=normal&p_p_mode=view&p_p_cacheability=cacheLevelPage"
                       "&p_p_col_id=column-1&p_p_col_count=2")
USER_AGENT = "Mozilla/5.0 (Windows NT 10.0; Win64; x64)"
HTTP_TIMEOUT = 60
# months searched backwards from the current one for the latest public selection list
SELECTION_LIST_LOOKBACK_MONTHS = 3

# RIC exchange suffixes that differ on Yahoo Finance; the others are identical
YAHOO_SUFFIXES = {"S": "SW", "I": "IR"}
# exchanges where Yahoo writes share classes as "-A"/"-B" (RIC: "INVEb.ST", Yahoo: "INVE-B.ST")
SHARE_CLASS_SUFFIXES = {"ST", "CO", "HE", "OL"}
SEARCH_RESULTS = 10
SEARCH_PAUSE_SECONDS = 0.2  # throttle requests to Yahoo Finance
# words ignored when comparing company names
NAME_STOP_WORDS = {"AG", "AB", "AS", "ASA", "CO", "CORP", "GROUP", "GRP", "HLDG", "HLDGS", "HOLDING",
                   "HOLDINGS", "INC", "LTD", "NV", "OYJ", "PLC", "PREF", "SA", "SE", "SPA", "THE"}

SYMBOL_COLUMNS = ["RIC", "Instrument_Name", "Exchange", "Yahoo_Symbol", "Source"]


# ----- Selection list -----

def _api_month(date: dt.date) -> str:
    return date.strftime("%B %Y")  # the page's month pickers use e.g. "October 2026"


def _curl(url: str, cookie_jar: Path, params: dict[str, str] | None = None,
          headers: dict[str, str] | None = None) -> bytes:
    """GET ``url`` with curl, sharing cookies through ``cookie_jar``.

    curl is used instead of Python's HTTP clients because it verifies certificates against the
    operating system's trust store: stoxx.com chains up to a root CA that Python's bundled
    certificates (certifi) no longer include.
    """
    command = ["curl", "--silent", "--show-error", "--fail", "--location", "--max-time", str(HTTP_TIMEOUT),
               "--user-agent", USER_AGENT, "--cookie", str(cookie_jar), "--cookie-jar", str(cookie_jar)]
    for name, value in (headers or {}).items():
        command += ["--header", f"{name}: {value}"]
    if params:
        command.append("--get")
        for name, value in params.items():
            command += ["--data-urlencode", f"{name}={value}"]
    command.append(url)
    return subprocess.run(command, capture_output=True, check=True).stdout


def find_public_selection_list(index_symbol: str, cookie_jar: Path, today: dt.date | None = None) -> str:
    """URL of the most recent public selection list (CSV) of ``index_symbol``."""
    today = today or dt.date.today()
    first_month = (pd.Timestamp(today) - pd.DateOffset(months=SELECTION_LIST_LOOKBACK_MONTHS - 1)).date()
    prefix = f"_{_PORTLET}_"
    params = {f"{prefix}cmd": "getStoxxSLData",
              f"{prefix}fromdate": _api_month(first_month),
              f"{prefix}todate": _api_month(today),
              f"{prefix}symbols": index_symbol}
    # the endpoint expects the session cookies set by the page
    _curl(SELECTION_LISTS_PAGE, cookie_jar)
    response = _curl(SELECTION_LISTS_API, cookie_jar, params=params,
                     headers={"X-Requested-With": "XMLHttpRequest", "Referer": SELECTION_LISTS_PAGE})
    return _public_list_url(json.loads(response), index_symbol)


def _public_list_url(api_response: dict, index_symbol: str) -> str:
    """Pick the latest ``slpublic`` CSV link of ``index_symbol`` from the API response.

    ``data`` is a JSON-encoded list with one row per index, whose ``slpublic`` field is an HTML link.
    """
    links = []
    for row in json.loads(api_response["data"]):
        if row.get("symbol", "").upper() != index_symbol.upper():
            continue
        match = re.search(r"href='([^']+\.csv)'", row.get("slpublic") or "")
        if match:
            links.append(match.group(1))
    if not links:
        raise RuntimeError(f"No public selection list found for {index_symbol} on {SELECTION_LISTS_PAGE}.")
    latest = max(links, key=lambda link: re.search(r"(\d{8})\.csv$", link).group(1))
    return f"{STOXX_URL}/{latest.lstrip('/')}"


def download_selection_list(index_symbol: str, snapshot_dir: Path) -> pd.DataFrame:
    """Download the latest public selection list, keeping a copy in ``snapshot_dir``.

    If stoxx.com cannot be reached, the most recent copy in ``snapshot_dir`` is used.
    """
    snapshot_dir.mkdir(parents=True, exist_ok=True)
    try:
        with tempfile.TemporaryDirectory() as session_dir:
            cookie_jar = Path(session_dir) / "cookies.txt"
            url = find_public_selection_list(index_symbol, cookie_jar)
            content = _curl(url, cookie_jar)
        snapshot = snapshot_dir / url.rsplit("/", 1)[1]
        snapshot.write_bytes(content)
        logger.info("Downloaded the %s selection list %s.", index_symbol, snapshot.name)
    except (OSError, subprocess.CalledProcessError, RuntimeError, ValueError, KeyError) as error:
        snapshots = sorted(snapshot_dir.glob(f"slpublic_{index_symbol.lower()}_*.csv"))
        if not snapshots:
            raise RuntimeError(f"Cannot download the {index_symbol} selection list and no local copy "
                               f"exists in {snapshot_dir}.") from error
        snapshot = snapshots[-1]
        logger.warning("Cannot download the %s selection list (%s); using %s.", index_symbol, error, snapshot.name)
    return read_selection_list(snapshot)


def read_selection_list(path: Path) -> pd.DataFrame:
    return pd.read_csv(path, sep=";", dtype=str)


def index_members(selection_list: pd.DataFrame) -> pd.DataFrame:
    """Rows of the index members (the other rows are candidates that were not selected)."""
    if "Index Membership" not in selection_list.columns:
        return selection_list.iloc[:0]
    return selection_list[selection_list["Index Membership"].notna()].reset_index(drop=True)


def current_members(index_symbol: str, snapshot_dir: Path) -> pd.DataFrame:
    """Index members from the latest selection list that marks them.

    The list of a quarterly review month (e.g. December) is published before the review is
    completed and leaves ``Index Membership`` empty; the members of the most recent earlier
    list stay valid until the review takes effect.
    """
    members = index_members(download_selection_list(index_symbol, snapshot_dir))
    if not members.empty:
        return members
    for snapshot in sorted(snapshot_dir.glob(f"slpublic_{index_symbol.lower()}_*.csv"), reverse=True):
        members = index_members(read_selection_list(snapshot))
        if not members.empty:
            logger.warning("The latest %s selection list marks no index members (published before the "
                           "quarterly review is completed); using the members in %s.", index_symbol, snapshot.name)
            return members
    raise RuntimeError(f"No {index_symbol} selection list in {snapshot_dir} marks the index members.")


# ----- RIC to Yahoo symbol -----

def rule_candidates(ric: str) -> list[str]:
    """Yahoo symbols a RIC most likely corresponds to, in order of preference."""
    root, _, suffix = ric.rpartition(".")
    suffix = YAHOO_SUFFIXES.get(suffix, suffix)
    match = re.fullmatch(r"([A-Z0-9-]+?)([a-z_]+)", root)  # trailing RIC markers, e.g. "n", "b", "_p"
    base = match.group(1) if match else root
    roots = []
    if match and suffix in SHARE_CLASS_SUFFIXES and re.fullmatch(r"[a-z]", match.group(2)):
        roots.append(f"{base}-{match.group(2).upper()}")
    roots.append(base)
    if suffix == "DE" and base.endswith("G"):
        roots.append(base[:-1])  # e.g. "SIEG" -> "SIE"
    return list(dict.fromkeys(f"{candidate}.{suffix}" for candidate in roots))


def _name_tokens(name: str) -> list[str]:
    name = name.upper().replace("Ä", "AE").replace("Ö", "OE").replace("Ü", "UE")
    name = unicodedata.normalize("NFKD", name).encode("ascii", "ignore").decode()
    return [token for token in re.findall(r"[A-Z0-9]+", name) if token not in NAME_STOP_WORDS]


def _spells_leading_words(tokens: list[str], other_tokens: list[str]) -> bool:
    """Whether ``tokens`` glued together spell the first words of ``other_tokens`` ("CAP GEMINI" / "CAPGEMINI")."""
    joined, prefix = "".join(tokens), ""
    for token in other_tokens:
        prefix += token
        if len(prefix) >= len(joined):
            return prefix == joined
    return False


def names_match(name: str, other: str) -> bool:
    """Whether two spellings of a company name plausibly refer to the same company.

    The first word of one name must be a word of the other, or one name must spell out the
    leading words of the other; "BAYER" therefore does not match "BAYERISCHE MOTOREN WERKE".
    """
    tokens, other_tokens = _name_tokens(name), _name_tokens(other)
    if not tokens or not other_tokens:
        return False
    return (tokens[0] in other_tokens or other_tokens[0] in tokens
            or _spells_leading_words(tokens, other_tokens) or _spells_leading_words(other_tokens, tokens))


def search_yahoo_symbol(name: str, suffix: str, exclude: frozenset[str] = frozenset()) -> str | None:
    """Yahoo symbol of the equity named ``name`` listed with exchange ``suffix``, if one is found.

    Symbols in ``exclude`` (already assigned to other instruments) are skipped: related companies
    share words, e.g. "PORSCHE AUTOMOBIL HLDG" would otherwise match Dr. Ing. h.c. F. Porsche.
    """
    tokens = _name_tokens(name)
    queries = list(dict.fromkeys([name] + tokens[:1]))
    for query in queries:
        try:
            quotes = yf.Search(query, max_results=SEARCH_RESULTS, news_count=0).quotes
        except Exception as error:  # yfinance raises a variety of network/parsing errors
            logger.warning("Yahoo search for %r failed: %s", query, error)
            quotes = []
        time.sleep(SEARCH_PAUSE_SECONDS)
        for quote in quotes:
            symbol = quote.get("symbol", "")
            if quote.get("quoteType") != "EQUITY" or not symbol.endswith(f".{suffix}") or symbol in exclude:
                continue
            if any(names_match(name, quote.get(field) or "") for field in ("shortname", "longname")):
                return quote["symbol"]
    return None


def _symbols_with_prices(symbols: list[str]) -> set[str]:
    if not symbols:
        return set()
    close = yf.download(symbols, period="5d", interval="1d", progress=False, auto_adjust=True,
                        threads=True)["Close"]
    if isinstance(close, pd.Series):
        close = close.to_frame(symbols[0])
    return set(close.columns[close.notna().any()])


def resolve_yahoo_symbols(members: pd.DataFrame, mapping_file: Path) -> pd.DataFrame:
    """Yahoo symbol of each member, from ``mapping_file`` or resolved and appended to it.

    Rows already in the file are never changed, so manual corrections are kept; a RIC that
    could not be resolved is stored with an empty symbol and is not retried.
    """
    mapping = (pd.read_csv(mapping_file, dtype=str, keep_default_na=False) if mapping_file.is_file()
               else pd.DataFrame(columns=SYMBOL_COLUMNS))
    new = members[~members["RIC"].isin(mapping["RIC"])]
    if not new.empty:
        logger.info("Resolving Yahoo symbols of %d new constituents...", len(new))
        candidates = {ric: rule_candidates(ric) for ric in new["RIC"]}
        tradable = _symbols_with_prices(sorted({symbol for symbols in candidates.values() for symbol in symbols}))

        by_rule = {ric: next((candidate for candidate in candidates[ric] if candidate in tradable), None)
                   for ric in new["RIC"]}
        taken = (set(mapping["Yahoo_Symbol"]) | set(by_rule.values())) - {"", None}

        rows = []
        for member in new.itertuples(index=False):
            ric = member.RIC
            symbol, source = by_rule[ric], "rule"
            if symbol is None:
                suffix = candidates[ric][0].rsplit(".", 1)[1]
                symbol, source = search_yahoo_symbol(member.Instrument_Name, suffix, frozenset(taken)), "search"
                taken.add(symbol)
            if symbol is None:
                logger.warning("No Yahoo symbol found for %s (%s); add it to %s.",
                               ric, member.Instrument_Name, mapping_file.name)
                symbol, source = "", "unresolved"
            rows.append({"RIC": ric, "Instrument_Name": member.Instrument_Name, "Exchange": member.Exchange,
                         "Yahoo_Symbol": symbol, "Source": source})
        mapping = pd.concat([mapping, pd.DataFrame(rows, columns=SYMBOL_COLUMNS)], ignore_index=True)
        mapping.to_csv(mapping_file, index=False)

    return members[["RIC"]].merge(mapping, on="RIC", how="left")


@cache
def _cached_constituents(index_symbol: str, data_dir: Path) -> tuple[str, ...]:
    members = current_members(index_symbol, data_dir / "selection_lists")
    resolved = resolve_yahoo_symbols(members, data_dir / "yahoo_symbols.csv")
    symbols = resolved["Yahoo_Symbol"].dropna()
    symbols = symbols[symbols != ""]
    logger.info("%s: %d constituents, %d with a Yahoo symbol.", index_symbol, len(members), len(symbols))
    return tuple(sorted(set(symbols)))


def constituents(index_symbol: str, data_dir: Path) -> list[str]:
    """Yahoo symbols of the current members of a STOXX index (fetched once per process)."""
    return list(_cached_constituents(index_symbol, data_dir))
