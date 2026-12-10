"""Write the loguru logs (ours and python-sc2's) to a file in logs/, in addition to the terminal."""

from datetime import datetime
from pathlib import Path

from loguru import logger

LOG_DIR = Path(__file__).parent.parent / "logs"  # project root/logs


def new_log_path(run_name: str) -> Path:
    """A fresh log file path, e.g. logs/zealot_vs_stalker_2026-12-10_17-25-53.log"""
    stamp = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    return LOG_DIR / f"{run_name}_{stamp}.log"


def setup_logging(log_path: Path) -> None:
    """Add a file sink. Call it once per process (the game process too) with the same path.

    The file is written during the run, not only at the end, so a crash still leaves its log.
    """
    log_path.parent.mkdir(exist_ok=True)
    # mode="a": each process appends whole lines, so the env process and the game process
    # can share one file. enqueue=True writes from a background thread (never blocks a step).
    logger.add(log_path, level="DEBUG", enqueue=True, mode="a")
