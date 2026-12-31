import json

import numpy as np
import pytest

from cleangat.tracin import KINDS
from cleangat.tracin_page import DOSES, FILTERS, GROUPS, grouped, main, rule_curves, setting_name


def scored(mrr):
    return {"valid": {"mrr": mrr}, "test": {"mrr": mrr / 2}, "curve": [[1, mrr / 2], [2, mrr]]}


@pytest.fixture
def results(tmp_path):
    """Every file the page reads, with made-up numbers in the shape the reports write."""
    data = tmp_path / "data"
    data.mkdir()
    write = lambda path, content: path.write_text(json.dumps(content))
    rules = {"train_plain/seed0": scored(0.26), "train_valid/seed0": scored(0.5), "all_plain/decoys": scored(0.2), "train_plain/decoys": scored(0.03)}
    for i, dose in enumerate(DOSES):
        rules[f"all_heldout/train_{dose}"] = scored(0.58 - i / 100)
        for f in FILTERS:
            rules |= {f"{f}_{rule}/{graph}_{dose}": scored(0.2 + i / 100) for rule, graph in (("pairs", "train"), ("copies", "train"), ("plain", "scrambled"), ("plain", "train"))}
    write(data / "collected.json", {"rules": rules, "traces": {}, "robokop": {f"robokop_{f}_{r}": scored(0.3) for f in FILTERS for r in ("plain", "pairs")},
                                    "tuning": {"rate0.001_l20_false4_size256": scored(0.26), "rate0.0003_l20_false4_size256": scored(0.25)}, "counts": {}})
    lead = {kind: [[1.0, 0.5, -0.25], [0.0, 0.0, 0.0]] for kind in KINDS}
    group = {"lead": lead, "edge": lead, "wrong_answer": lead}
    middle = {k: {"joined": 0.2, "joined_se": 0.01} for k in ("best", "degree", "random")}
    for f in FILTERS:
        for graph in ("seed0", "train_025", "train_100"):
            write(data / f"fb_{f}_{graph}.json", {"epoch": 5, "groups": {"all": group}})
        write(data / f"robokop_{f}_plain.json", {"epoch": 5, "groups": {"all": group, "twin": group, "no_twin": group}, "middles": middle})
    for dose in DOSES[:3]:
        change = [{"mean": -0.1, "se": 0.01}] * 3
        write(data / f"ends_all_{dose}.json", {"edges": [3, 2, 1], "before": [0.5] * 3, "change": {"plain": change, "heldout": change}})
        write(data / f"ends_scrambled_{dose}.json", {"edges": [3, 2, 1], "before": [0.5] * 3, "change": {"scrambled": change}})
    write(data / "robokop_twins.json", {"models": {f"{f}_{r}": {"all": 0.3, "twin": 0.5, "no_twin": 0.1} for f in FILTERS for r in ("plain", "pairs")}})
    write(tmp_path / "surgery.json", {"variants": {name: {"groups": {"all": {"gat": 0.6 - i / 10, "lookup": 0.26}}} for i, name in enumerate(["fb15k237_seed0", *(f"fb15k237_train_{d}" for d in DOSES)])}})
    write(tmp_path / "look.json", {"scores": {"similarity": {"mrr": 0.37, "mrr_with_twin": 0.6, "mrr_without_twin": 0.1}}})
    return tmp_path


def test_every_figure_is_drawn(results):
    main([f"--results-dir={results / 'data'}", f"--surgery={results / 'surgery.json'}", f"--robokop-lookalikes={results / 'look.json'}", f"--figures-dir={results / 'figures'}"])
    drawn = sorted(p.stem.removeprefix("distmult-tracin-") for p in (results / "figures").glob("*.png"))
    assert drawn == ["ends", "lead", "middles", "robokop", "robokop-lead", "rules", "settings", "shield"]


def test_the_groups_hold_every_kind_once():
    assert sorted(kind for _, kinds in GROUPS for kind in kinds) == sorted(KINDS)
    assert sum(grouped({kind: np.full((2, 3), i) for i, kind in enumerate(KINDS)})) == 6 * sum(range(len(KINDS)))


def test_shielded_curves_start_from_the_earlier_runs_and_the_diagnostic_is_only_there(results):
    collected, surgery = (json.loads((results / name).read_text()) for name in ("data/collected.json", "surgery.json"))
    shielded, free = (rule_curves(collected, surgery, f) for f in ("all", "train"))
    assert shielded["plain"][0] == 0.6 and free["plain"][0] == 0.26 and "heldout" in shielded and "heldout" not in free


@pytest.mark.parametrize("run, name", [
    ("rate0.001_l20_false4_size256", "usual settings"), ("rate0.001_l21e-6_false32_size256", "L2 penalty 1e-6, 32 false edges per true one"),
    ("rate0.0003_l20_false4_size256", "learning rate 0.0003"), ("rate0.001_l20_false4_size256_uniform0.5", "wrong nodes uniform for a share 0.5")])
def test_a_setting_is_named_by_what_it_changes(run, name):
    assert setting_name(run) == name
