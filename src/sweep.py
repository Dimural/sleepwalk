"""The main experiment: every kind of night for every walker. Safe to stop and restart:
finished days and nights are skipped. python src/sweep.py
"""
import csv
import os

from sleep import night_name, prepare, sleep
from terrain import split
from train import run

LEVELS, WALKERS, DAY = 4, 5, 12_000_000
NIGHTS = [("dream", 0.0), ("dream", 0.4), ("dream", 1.0), ("awake", 0.0), ("random_start", 0.0),
          ("dream", 0.2), ("dream", 0.6), ("dream", 0.8)]


def day_finished(folder):
    path = os.path.join(folder, "log.csv")
    if not os.path.exists(path):
        return False
    with open(path) as f:
        return any(float(row["steps"]) > 0.98 * DAY for row in csv.DictReader(f))


if __name__ == "__main__":
    for walker in range(WALKERS):
        name = f"gap_levels{LEVELS}_run{walker}"  # the M3 walkers, plus two more
        folder = os.path.join("runs", name)
        if not day_finished(folder):
            run(name, split(LEVELS)[0], walker, DAY)
        left = [n for n in NIGHTS if not os.path.exists(os.path.join(folder, night_name(*n), "result.json"))]
        prepared = prepare(folder, LEVELS) if left else None
        for condition, w in left:
            print(walker, sleep(folder, LEVELS, condition, w, prepared=prepared), flush=True)
