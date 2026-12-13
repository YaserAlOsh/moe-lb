"""Correctness of the analysis pipeline: the report tables must be regenerated exactly from the committed result CSVs,
and the tuning seed (10) and smoke runs must never enter a reported mean."""
import os, subprocess, sys

import pandas as pd
import pytest

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
TABLES = os.path.join(ROOT, "paper", "tables")


@pytest.fixture(scope="module")
def regenerated(tmp_path_factory):
    if not os.path.exists(os.path.join(ROOT, "results", "main", "summary.csv")):
        pytest.skip("results/ not present")
    pytest.importorskip("matplotlib")
    out = tmp_path_factory.mktemp("repro")
    subprocess.run([sys.executable, os.path.join(ROOT, "scripts", "report_numbers.py"), ROOT, str(out)], check=True,
                   capture_output=True)
    return out


@pytest.mark.parametrize("name", sorted(f for f in os.listdir(TABLES) if f.endswith(".tex")) if os.path.isdir(TABLES) else [])
def test_tables_regenerate_exactly(regenerated, name):
    assert open(os.path.join(TABLES, name)).read() == open(os.path.join(regenerated, name)).read()


def test_main_figure_written(regenerated):
    assert os.path.getsize(os.path.join(regenerated, "fig_sweep.pdf")) > 1000


def test_reported_cells_have_exactly_seeds_0_1_2():
    d = pd.read_csv(os.path.join(ROOT, "results", "main", "summary.csv"))
    full = d[d.steps == 3051]
    rep = full[full.seed.isin([0, 1, 2])]
    for (ctrl, delay, sched), g in rep.groupby(["ctrl", "delay", "schedule"]):
        assert sorted(g.seed) == [0, 1, 2], (ctrl, delay, sched, sorted(g.seed))
    assert set(full.seed) - {0, 1, 2} <= {10}          # anything else would be an unexplained seed
