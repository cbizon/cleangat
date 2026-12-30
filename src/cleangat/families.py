"""Group a pole's top nodes into families of near-duplicates.

ROBOKOP carries blocks of nearly identical nodes: lipid-species pathway
variants ("Cardiolipin Biosynthesis CL(i-13:0/a-25:0/...)"), and 3,968 nodes
whose text embeddings are identical. A unit whose top 200 nodes are one such
block has learned that block, not necessarily a feature, and a labeller
reading 200 rows of the same name would think the unit far more specific
than the evidence says. So top lists are shown by family, with sizes, and a
pole's number of distinct families is reported.

Two nodes are in one family when they share a category set and either
  - their SapBERT embeddings have cosine >= ``threshold``, or
  - their names agree after dropping bracketed parts, digits and punctuation
    (which is exactly where lipid-species variants differ).
Families are the connected components of that relation.

The threshold is high on purpose. SapBERT crowds nodes together: among 2,000
random nodes, a tenth have a nearest neighbour above 0.95 cosine, so 0.95
would merge unrelated things. The lipid variants sit at 0.99 and above.
"""

import re

import numpy as np
from scipy import sparse
from scipy.sparse.csgraph import connected_components

DEFAULT_THRESHOLD = 0.985
_BRACKETED = re.compile(r"\([^)]*\)|\[[^\]]*\]")
_NOT_LETTERS = re.compile(r"[^a-z]+")


def name_key(name: str) -> str:
    """A name with bracketed parts, digits and punctuation removed, lowercased."""
    return _NOT_LETTERS.sub(" ", _BRACKETED.sub(" ", name.lower())).strip()


def link_evidence(
    index: np.ndarray, text: np.ndarray, categories: np.ndarray, names: np.ndarray, threshold: float = DEFAULT_THRESHOLD
) -> dict[str, np.ndarray]:
    """The pairwise facts families are built from, for inspecting them.

    ``cosine`` (n, n), ``same_name`` and ``same_categories`` (n, n) booleans,
    and ``linked``, the pairs joined directly.
    """
    embedding = np.asarray(text[index], dtype=np.float32)
    norms = np.linalg.norm(embedding, axis=1, keepdims=True)
    embedding = embedding / np.where(norms > 0, norms, 1.0)
    cosine = embedding @ embedding.T
    keys = np.array([name_key(n) for n in names[index]], dtype=object)
    same_name = (keys[:, None] == keys[None, :]) & (keys[:, None] != "")
    cats = categories[index]
    same_categories = (cats[:, None, :] == cats[None, :, :]).all(axis=2)
    linked = ((cosine >= threshold) | same_name) & same_categories
    return {"cosine": cosine, "same_name": same_name, "same_categories": same_categories, "linked": linked}


def family_labels(
    index: np.ndarray, text: np.ndarray, categories: np.ndarray, names: np.ndarray, threshold: float = DEFAULT_THRESHOLD
) -> np.ndarray:
    """Family id (0..F-1, in order of first appearance) for each node in ``index``."""
    linked = link_evidence(index, text, categories, names, threshold)["linked"]
    _, component = connected_components(sparse.csr_matrix(linked), directed=False)
    # renumber by first appearance, so family 0 holds the strongest node
    _, first = np.unique(component, return_index=True)
    order = np.argsort(np.argsort(first))
    return order[component]


def effective_families(labels: np.ndarray) -> float:
    """exp(entropy) of family sizes: how many equally sized families the pole is worth."""
    sizes = np.bincount(labels).astype(np.float64)
    p = sizes / sizes.sum()
    return float(np.exp(-(p * np.log(p)).sum()))
