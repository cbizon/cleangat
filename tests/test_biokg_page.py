import json

import pytest

from cleangat import biokg_page
from cleangat.biokg import METHODS
from cleangat.findings import GRAPHS


def _row(level, name="r", share=0.1, near=0.95):
    mrr = {m: level * (1 + 0.1 * i / len(METHODS)) for i, m in enumerate(METHODS)}
    none = min(level, 0.9)
    return {"name": name, "share": share, "edges": 1000, "near_copy_share": near, "mrr": mrr, "mrr_near": mrr, "mrr_far": mrr,
            "wrong_backed_as_strongly": {"median": 1.0, "bands": [none, (1 - none) / 2, (1 - none) / 4, (1 - none) / 4]}}


def _degree(level):
    return {"rotate": {"by_degree": [{"low": low, "high": 2 * low or 1, "edges": 400, "mrr": level} for low in (0, 1, 2, 4, 8)]}}


def _files():
    summary = {g: {"all": _row(0.2 + 0.1 * i), "degree": _degree(0.3), "relations": [_row(0.1 * (k + i + 1), f"relation {k}") for k in range(3)]} for i, g in enumerate(GRAPHS)}
    summary["ogbl_biokg"]["relations"].append(_row(0.4, "function-function", 0.3))
    summary["ogbl_biokg"]["blocks"] = {name: {"share": 0.2, "without": _row(0.3), "degree_without": _degree(0.2)} for name in biokg_page.BLOCK_NAMES}
    ends = _row(0.3)["mrr"]
    summary["ogbl_biokg"]["blocks"]["function-function"]["by_kept_end"] = {"less connected": ends, "more connected": ends}
    linked = {"scores": {name: {key: {"mrr": 0.1, "wrong_above": value} for key, value in (("all", 0.5), ("linked", 0.8), ("not_linked", 0.2))} for name in ("guessing", "popular", "rotate", "distmult")}}
    cuts = {"targets": 2000, "graphs": {g: {"mrr": {"rotate_seed0": 0.5, "rotate_seed1": 0.6, "both_near": 0.4}} for g in ("functions", "functions_paths_cut", "functions_others_cut")}}
    variants = {g: {"mrr": {m: 0.1 for m in ("guessing", "popular", "copying", "distmult", "rotate")}} for g in ("drugs", "drugs_by_edge", "drugs_shuffled", "drugs_merged", "drugs_merged_shuffled")}
    return {"summary": summary, "linked": linked, "cuts": cuts, "variants": variants}


def test_relations_with_few_near_copy_edges_are_left_out():
    assert biokg_page.enough_near_copies(_row(0.3, near=0.1)) and not biokg_page.enough_near_copies(_row(0.3, near=0.05))
    assert biokg_page.singled_out(_row(0.3)) == 0.3


def test_every_figure_is_written_from_the_command_line(tmp_path, capsys):
    for name, content in _files().items():
        (tmp_path / f"{name}.json").write_text(json.dumps(content))
    biokg_page.main(["--data-dir", str(tmp_path), "--figures-dir", str(tmp_path / "figures")])
    written = sorted(path.name for path in (tmp_path / "figures").iterdir())
    assert written == [f"biokg-{name}.png" for name in ("blocks", "ends", "functions", "linked", "property", "side-effects", "singled-out")]
    assert all((tmp_path / "figures" / name).stat().st_size > 10_000 for name in written) and "wrote 7 figures" in capsys.readouterr().out


def test_a_score_beyond_the_axis_is_refused_rather_than_cut_off():
    import matplotlib.pyplot as plt

    _, ax = plt.subplots()
    with pytest.raises(ValueError, match="beyond the end"):
        biokg_page._bars(ax, [("a", {"x": 0.9})], (("x", "X", "#000000"),), 0.75)
    with pytest.raises(ValueError, match="beyond the end"):
        biokg_page._dots(ax, [("a", {"x": 0.9})], (("x", "X", "#000000", "o", 50),), 0.75)
