import numpy as np
import pytest

from cleangat.families import effective_families, family_labels, name_key


def test_name_key_drops_bracketed_parts_digits_and_punctuation():
    a = "Cardiolipin Biosynthesis CL(i-13:0/a-25:0/i-13:0/i-14:0),Disease"
    b = "Cardiolipin Biosynthesis CL(a-13:0/i-15:0/a-21:0/i-14:0),Disease"
    assert name_key(a) == name_key(b) == "cardiolipin biosynthesis cl disease"
    assert name_key("PA[12:0]") == "pa"


def _setup():
    rng = np.random.default_rng(0)
    text = rng.standard_normal((6, 16)).astype(np.float16)
    text[1] = text[0]  # identical embedding
    names = np.array(["alpha", "beta", "TG(1:0)", "TG(2:0)", "gamma", "alpha"], dtype=object)
    categories = np.array([[1, 0]] * 5 + [[0, 1]], dtype=np.uint8)
    return text, categories, names


def test_families_join_identical_embeddings_and_matching_names():
    text, categories, names = _setup()
    labels = family_labels(np.arange(6), text, categories, names)
    # 0,1 identical text; 2,3 same name key; 4 alone; 5 shares 0's name but not its categories
    assert labels.tolist() == [0, 0, 1, 1, 2, 3]


def test_families_are_numbered_by_first_appearance():
    text, categories, names = _setup()
    labels = family_labels(np.array([4, 2, 0, 3, 1]), text, categories, names)
    assert labels.tolist() == [0, 1, 2, 1, 2]


def test_effective_families():
    assert effective_families(np.array([0, 1, 2, 3])) == pytest.approx(4.0)
    assert effective_families(np.zeros(200, dtype=int)) == pytest.approx(1.0)
    assert 1.0 < effective_families(np.array([0] * 9 + [1])) < 2.0


def test_link_evidence_matches_the_families():
    from cleangat.families import link_evidence

    text, categories, names = _setup()
    ev = link_evidence(np.arange(6), text, categories, names)
    assert ev["linked"][0, 1] and ev["linked"][2, 3] and not ev["linked"][0, 5]
    assert ev["same_name"][0, 5] and not ev["same_categories"][0, 5]
    assert ev["cosine"][0, 1] == pytest.approx(1.0, abs=1e-3)
