import datetime as dt
import os
import pickle

import pandas as pd
import pytest

from equity_strategy import cli
from equity_strategy.data import backup
from equity_strategy.data.backup import BackupError, Operation, plan_backup, run_backup
from equity_strategy.data.downloader import YahooDataDownloader

INFO = pd.DataFrame({"marketCap": [1.0, 2.0]}, index=["A", "B"])


def _save(obj, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "wb") as handle:
        pickle.dump(obj, handle)


def _raw_intraday(days, tickers=("A", "B")):
    index = pd.DatetimeIndex([f"{day} 14:30" for day in days], tz="UTC")
    return pd.DataFrame(1.0, index=index, columns=pd.MultiIndex.from_tuples(("Close", t) for t in tickers))


def _stored_day(n_prices=2):
    values = [1.0] * n_prices + [float("nan")] * (2 - n_prices)
    return pd.DataFrame([values], columns=["A", "B"], index=pd.DatetimeIndex(["2026-01-01 14:30"], tz="UTC"))


@pytest.fixture
def data_dir(tmp_path):
    """A dataset folder after a completed download: every raw file is stored in the merged datasets."""
    folder = tmp_path / "data" / "SP500"
    _save({"2026-11-02": _stored_day(), "2026-11-03": _stored_day()}, folder / "close_intraday_adj.pkl")
    _save(pd.DataFrame({"Close": [1.0]}), folder / "prices_daily.pkl")
    _save(pd.DataFrame({"A": [1.0]}), folder / "mktcap.pkl")
    _save({"2026-11-02": INFO}, folder / "stk_data.pkl")
    _save(_raw_intraday(["2026-11-02", "2026-11-03"]), folder / "prices_intraday_2026-11-08.pkl")
    _save([INFO, dt.date(2026, 11, 2)], folder / "stk_data_2026-11-02.pkl")
    _save({}, folder / "index.pkl")  # legacy
    _save([], folder / "retvol_daily_2026-11-08.pkl")  # cache
    (folder / "selection_lists").mkdir()
    (folder / "selection_lists" / "slpublic_sxxp_20261102.csv").write_text("a;b\n")
    (folder / "yahoo_symbols.csv").write_text("RIC,Yahoo_Symbol\n")
    return folder


def _by_name(actions):
    return {action.source.name: action for action in actions}


def _snapshot(folder):
    files = (p for p in folder.rglob("*") if p.is_file())
    return sorted((p.relative_to(folder), p.stat().st_size, p.stat().st_mtime) for p in files)


def test_plan_classifies_files_and_touches_nothing(data_dir, tmp_path):
    before = _snapshot(data_dir)

    actions = _by_name(plan_backup("SP500", tmp_path / "backup", data_dir=data_dir))

    assert {name for name, a in actions.items() if a.operation is Operation.COPY} == {
        "close_intraday_adj.pkl", "prices_daily.pkl", "mktcap.pkl", "stk_data.pkl", "yahoo_symbols.csv",
        "slpublic_sxxp_20261102.csv"}
    assert {name for name, a in actions.items() if a.operation is Operation.MOVE} == {
        "prices_intraday_2026-11-08.pkl", "stk_data_2026-11-02.pkl"}
    assert "retvol_daily_2026-11-08.pkl" not in actions and "index.pkl" not in actions  # left alone
    assert actions["slpublic_sxxp_20261102.csv"].destination == (
        tmp_path / "backup" / "SP500" / "selection_lists" / "slpublic_sxxp_20261102.csv")
    assert _snapshot(data_dir) == before


def test_run_copies_needed_files_moves_stored_ones_and_is_incremental(data_dir, tmp_path):
    target = tmp_path / "backup" / "SP500"

    run_backup(plan_backup("SP500", tmp_path / "backup", data_dir=data_dir))

    for name in ("close_intraday_adj.pkl", "stk_data.pkl", "yahoo_symbols.csv"):
        assert (data_dir / name).read_bytes() == (target / name).read_bytes()
    assert (target / "selection_lists" / "slpublic_sxxp_20261102.csv").is_file()
    for name in ("prices_intraday_2026-11-08.pkl", "stk_data_2026-11-02.pkl"):
        assert not (data_dir / name).exists() and (target / name).is_file()
    for name in ("retvol_daily_2026-11-08.pkl", "index.pkl"):
        assert (data_dir / name).is_file() and not (target / name).exists()
    assert not list(target.rglob("*.partial"))

    # a later backup copies only what changed
    _save({"2026-11-02": _stored_day(), "2026-11-03": _stored_day(), "2026-11-04": _stored_day()},
          data_dir / "close_intraday_adj.pkl")
    actions = _by_name(plan_backup("SP500", tmp_path / "backup", data_dir=data_dir))
    assert actions["close_intraday_adj.pkl"].operation is Operation.COPY
    assert actions["prices_daily.pkl"].operation is Operation.SKIP


@pytest.mark.parametrize("problem, expected", [
    # a download wrote its raw file but has not merged it yet
    (lambda d: _save(_raw_intraday(["2026-11-04"]), d / "prices_intraday_2026-11-09.pkl"),
     "prices_intraday_2026-11-09.pkl is not fully stored"),
    # a stored day holds fewer prices than the raw file
    (lambda d: _save({"2026-11-02": _stored_day(1), "2026-11-03": _stored_day()}, d / "close_intraday_adj.pkl"),
     "2026-11-02 (1 of 2 prices stored)"),
    # a stock-info snapshot not yet merged, or different from the stored one
    (lambda d: _save([INFO, dt.date(2026, 11, 9)], d / "stk_data_2026-11-09.pkl"),
     "stk_data_2026-11-09.pkl differs"),
    (lambda d: _save([INFO * 2, dt.date(2026, 11, 2)], d / "stk_data_2026-11-02.pkl"),
     "stk_data_2026-11-02.pkl differs"),
    # a half-written (unreadable) file
    (lambda d: (d / "prices_intraday_2026-11-08.pkl").write_bytes(b"\x80\x05 truncated"),
     "cannot check the raw downloads"),
    # a download is running
    (lambda d: (d / "download_in_progress.lock").write_text("running"), "a download is running"),
])
def test_unsafe_backup_stops_without_touching_any_file(data_dir, tmp_path, problem, expected):
    problem(data_dir)
    before = _snapshot(data_dir)

    with pytest.raises(BackupError, match=expected.replace("(", r"\(").replace(")", r"\)")):
        plan_backup("SP500", tmp_path / "backup", data_dir=data_dir)

    assert _snapshot(data_dir) == before and not (tmp_path / "backup").exists()


def test_different_file_with_the_same_name_in_the_backup_stops_the_backup(data_dir, tmp_path):
    target = tmp_path / "backup" / "SP500"
    target.mkdir(parents=True)
    (target / "stk_data_2026-11-02.pkl").write_bytes(b"something else")

    with pytest.raises(BackupError, match="already exists and differs"):
        plan_backup("SP500", tmp_path / "backup", data_dir=data_dir)
    assert (target / "stk_data_2026-11-02.pkl").read_bytes() == b"something else"


def test_identical_file_already_in_the_backup_is_removed_from_the_data_folder(data_dir, tmp_path):
    target = tmp_path / "backup" / "SP500"
    target.mkdir(parents=True)
    source = data_dir / "stk_data_2026-11-02.pkl"
    (target / source.name).write_bytes(source.read_bytes())
    os.utime(target / source.name, (source.stat().st_atime, source.stat().st_mtime))

    run_backup(plan_backup("SP500", tmp_path / "backup", data_dir=data_dir))

    assert not source.exists() and (target / source.name).is_file()


def test_file_changing_during_its_copy_stops_the_backup(data_dir, tmp_path, monkeypatch):
    real_copy = backup.shutil.copy2

    def copy_while_a_download_writes(source, destination):
        real_copy(source, destination)
        with open(source, "ab") as handle:
            handle.write(b"more data")

    monkeypatch.setattr(backup.shutil, "copy2", copy_while_a_download_writes)
    actions = plan_backup("SP500", tmp_path / "backup", data_dir=data_dir)

    with pytest.raises(BackupError, match="changed while being copied"):
        run_backup(actions)

    target = tmp_path / "backup" / "SP500"
    assert not list(target.rglob("*.pkl")) and not list(target.rglob("*.partial"))


def test_destination_must_differ_from_the_data_folder(data_dir):
    with pytest.raises(ValueError):
        plan_backup("SP500", data_dir.parent, data_dir=data_dir)


def test_cli_dry_run_and_stop_on_problems(data_dir, tmp_path, monkeypatch, capsys, caplog):
    monkeypatch.setattr(backup, "dataset_dir", lambda dataset: data_dir)

    cli.main(["--no-show", "backup", str(tmp_path / "backup"), "--datasets", "SP500"])
    assert "Dry run" in capsys.readouterr().out and not (tmp_path / "backup").exists()

    (data_dir / "download_in_progress.lock").write_text("running")
    with pytest.raises(SystemExit) as stopped:
        cli.main(["--no-show", "backup", str(tmp_path / "backup"), "--datasets", "SP500", "--execute"])
    assert stopped.value.code == 1
    assert "a download is running" in caplog.text and not (tmp_path / "backup").exists()


def test_cli_backs_up_to_the_configured_folder_by_default(data_dir, tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(backup, "dataset_dir", lambda dataset: data_dir)
    monkeypatch.setattr(cli.config, "BACKUP_ROOT", tmp_path / "Yahoo Finance Data")

    cli.main(["--no-show", "backup", "--datasets", "SP500"])

    assert str(tmp_path / "Yahoo Finance Data" / "SP500") in capsys.readouterr().out


def test_download_holds_the_lock_while_running_and_removes_it_even_after_an_error(tmp_path, monkeypatch):
    loader = YahooDataDownloader("SP500", data_dir=tmp_path)
    seen = []

    def failing_download(*args, **kwargs):
        seen.append(loader.download_lock_file.exists())
        raise ConnectionError("Yahoo unavailable")

    monkeypatch.setattr(loader, "download_intraday_prices", failing_download)

    with pytest.raises(ConnectionError):
        loader.download_latest_data()

    assert seen == [True] and not loader.download_lock_file.exists()
