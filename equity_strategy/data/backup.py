"""Back up the cached market data of a stock universe to another directory.

For each dataset folder (e.g. ``SP500/``), the backup goes to ``<destination>/<dataset>/``:

- files the code needs (the merged datasets, the STOXX symbol mapping and selection lists) are
  **copied**; a copy is skipped when the backup already holds the same file (same size and time);
- raw downloads whose content is stored in the merged datasets are **moved**;
- everything else is left alone: daily caches (``retvol_daily_*``, ``mkt_data_*``), which the code
  rebuilds, legacy files of the old scripts, results and any other file.

The backup is meant to run after a download has finished. To stay safe if it is started at the
wrong time, it first checks every dataset and stops, without copying or moving anything, when:

- a download is running (its ``download_in_progress.lock`` file exists);
- a raw intraday download is not fully stored: for some day, the merged dataset holds fewer valid
  prices than the raw file (after a merge it always holds at least as many, since a merge keeps,
  for each day, the version with the most valid prices);
- a raw stock-info snapshot differs from the one stored in the merged stock-info history;
- a file cannot be read, or a different file with the same name is already in the backup.

A file that changes while it is being copied also stops the backup.
"""
import logging
import os
import shutil
from dataclasses import dataclass
from enum import Enum
from pathlib import Path

import numpy as np
import pandas as pd

from equity_strategy.config import dataset_dir
from equity_strategy.data import yahoo_tools
from equity_strategy.data.downloader import YahooDataDownloader

logger = logging.getLogger(__name__)

# Files and folders the code reads (relative to the dataset folder)
NEEDED_FILES = ("close_intraday_adj.pkl", "prices_daily.pkl", "stk_data.pkl", "mktcap.pkl", "yahoo_symbols.csv")
NEEDED_FOLDERS = ("selection_lists",)


class BackupError(RuntimeError):
    """The backup is not safe to run; nothing was copied or moved."""

    def __init__(self, problems: list[str]):
        self.problems = problems
        super().__init__("Backup stopped, nothing was copied or moved:\n" + "\n".join(f"  - {p}" for p in problems))


class Operation(Enum):
    COPY = "copy"
    MOVE = "move"
    SKIP = "skip"  # already backed up


@dataclass(frozen=True)
class BackupAction:
    operation: Operation
    source: Path
    destination: Path
    reason: str


def _same_file(source: Path, destination: Path) -> bool:
    if not destination.is_file():
        return False
    src, dst = source.stat(), destination.stat()
    return src.st_size == dst.st_size and int(src.st_mtime) == int(dst.st_mtime)


def unstored_intraday_days(raw_file: Path, merged: yahoo_tools.IntradayPrices) -> list[str]:
    """Days of a raw intraday download whose prices are not all stored in the merged dataset.

    Uses the same rows as the merge (``merge_stock_prices``); prices are compared by count of valid
    values, since the stored prices are back-adjusted and differ from the raw ones.
    """
    close = pd.read_pickle(raw_file)["Close"]
    close = close.dropna(axis=0, thresh=int(yahoo_tools.MIN_VALID_FRACTION_DAILY * len(close.columns)))
    close = close.replace([np.inf, -np.inf], np.nan)
    close.index = pd.DatetimeIndex(pd.to_datetime(close.index, utc=True))
    labels = yahoo_tools.day_labels(close.index)

    unstored = []
    for day in sorted(set(labels)):
        raw_day = close[labels == day].groupby(level=0).first()  # a minute stored twice counts once
        n_raw = int(raw_day.notna().to_numpy().sum())
        n_stored = int(merged[day].notna().to_numpy().sum()) if day in merged else 0
        if n_stored < n_raw:
            unstored.append(f"{day} ({n_stored} of {n_raw} prices stored)")
    return unstored


def _copy_action(source: Path, destination: Path) -> BackupAction:
    if _same_file(source, destination):
        return BackupAction(Operation.SKIP, source, destination, "already backed up (same size and time)")
    return BackupAction(Operation.COPY, source, destination, "needed by the code")


def plan_backup(dataset: str, destination_root: Path, data_dir: Path | None = None) -> list[BackupAction]:
    """What a backup of ``dataset`` to ``destination_root/<dataset>`` would do, without touching any file.

    :raises BackupError: if the backup is not safe (see the module documentation)
    """
    source_dir = data_dir if data_dir is not None else dataset_dir(dataset)
    target_dir = Path(destination_root) / dataset
    if target_dir.resolve() == source_dir.resolve():
        raise ValueError("The backup destination must differ from the data folder.")
    loader = YahooDataDownloader(dataset, data_dir=source_dir)
    if loader.download_lock_file.exists():
        raise BackupError([f"{dataset}: a download is running ({loader.download_lock_file} exists). If no "
                           "download is running, a previous one was interrupted: delete that file and retry."])

    actions, problems = [], []

    def add_move(path: Path, reason: str) -> None:
        destination = target_dir / path.name
        if destination.exists() and not _same_file(path, destination):
            problems.append(f"{dataset}: {destination} already exists and differs from {path.name}")
        else:
            actions.append(BackupAction(Operation.MOVE, path, destination, reason))

    for name in NEEDED_FILES:
        if (source_dir / name).is_file():
            actions.append(_copy_action(source_dir / name, target_dir / name))
    for folder in NEEDED_FOLDERS:
        for path in sorted((source_dir / folder).glob("*")) if (source_dir / folder).is_dir() else []:
            if path.is_file():
                actions.append(_copy_action(path, target_dir / folder / path.name))

    try:
        raw_files = sorted(source_dir.glob(f"{loader.prices_intraday_prefix.name}*.pkl"))
        merged = pd.read_pickle(loader.close_intraday_file) if raw_files else {}
        for path in raw_files:
            unstored = unstored_intraday_days(path, merged)
            if unstored:
                problems.append(f"{dataset}: {path.name} is not fully stored in {loader.close_intraday_file.name}: "
                                f"{len(unstored)} day(s), e.g. {unstored[0]}")
            else:
                add_move(path, f"stored in {loader.close_intraday_file.name}")
        del merged

        info_files = sorted(source_dir.glob(f"{loader.stock_info_prefix.name}*.pkl"))
        stored_info = pd.read_pickle(loader.stock_info_file) if info_files else {}
        for path in info_files:
            info, snapshot_date = pd.read_pickle(path)
            stored = stored_info.get(snapshot_date.strftime("%Y-%m-%d"))
            if stored is None or not stored.equals(info):
                problems.append(f"{dataset}: {path.name} differs from the snapshot stored in "
                                f"{loader.stock_info_file.name}")
            else:
                add_move(path, f"stored in {loader.stock_info_file.name}")
    except Exception as error:  # unreadable or half-written file (e.g. while a download writes it)
        problems.append(f"{dataset}: cannot check the raw downloads ({type(error).__name__}: {error})")

    if problems:
        raise BackupError(problems)
    return actions


def run_backup(actions: list[BackupAction]) -> None:
    """Carry out the copies and moves of a plan made by :func:`plan_backup`.

    :raises BackupError: if a file changes while it is being copied
    """
    for action in actions:
        if action.operation is Operation.SKIP:
            continue
        action.destination.parent.mkdir(parents=True, exist_ok=True)
        if action.operation is Operation.COPY:
            # write under a temporary name first: an interrupted copy never replaces a good backup
            partial = action.destination.with_name(action.destination.name + ".partial")
            before = action.source.stat()
            shutil.copy2(action.source, partial)
            after = action.source.stat()
            if (before.st_size, before.st_mtime) != (after.st_size, after.st_mtime) or \
                    partial.stat().st_size != after.st_size:
                partial.unlink(missing_ok=True)
                raise BackupError([f"{action.source} changed while being copied: is a download running?"])
            os.replace(partial, action.destination)
        elif action.destination.exists():  # identical file already in the backup
            action.source.unlink()
        else:
            shutil.move(action.source, action.destination)
        logger.info("%s %s -> %s", action.operation.value, action.source.name, action.destination)


def format_plan(actions: list[BackupAction]) -> str:
    lines = []
    for action in actions:
        size_mb = action.source.stat().st_size / 1e6 if action.source.exists() else 0
        lines.append(f"  {action.operation.value:<4}  {size_mb:9.1f} MB  {action.source.name:<34} {action.reason}")
    for operation in (Operation.COPY, Operation.MOVE):
        selected = [a for a in actions if a.operation is operation]
        total = sum(a.source.stat().st_size for a in selected) / 1e6
        lines.append(f"  -> {operation.value}: {len(selected)} files, {total:,.1f} MB")
    return "\n".join(lines)
