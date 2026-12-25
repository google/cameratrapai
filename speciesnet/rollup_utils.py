# Copyright 2026 Google LLC
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     https://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Utilities for computing the rollup scores used by taxonomic rollup.

The rollup score of a taxon (a genus, family, order, class, or "animal") is the sum of
the scores of all classifier labels that belong to that taxon, including the label for
the taxon itself. Rollup scores are always computed from the scores of *all* classifier
labels, not just the top few. This matters when the classifier knows that an animal is,
e.g., a bird, but its scores are spread over dozens of bird species.
"""

import numpy as np

from speciesnet.constants import Classification
from speciesnet.taxonomy_utils import get_ancestor_at_level

# Taxonomic levels for which rollup scores are computed, from most to least specific.
ROLLUP_LEVELS = ("genus", "family", "order", "class", "kingdom")


class RollupIndex:
    """Maps classifier labels to the higher-level taxa they belong to.

    Rollup scores are computed as arrays with one value per taxon. The order of the
    values is defined by this class, and depends only on the model's labels and
    taxonomy, so the classifier and the ensemble can each create their own (identical)
    index. Since `run_model` keeps the results for every crop in memory until the end of
    the run, it converts these arrays to a much smaller format that leaves out low
    scores (see `to_dict()`).
    """

    def __init__(self, labels: list[str], taxonomy_map: dict) -> None:
        """Creates the index for a given model.

        Args:
            labels:
                List of classifier labels, in the order of the classifier's outputs.
            taxonomy_map:
                Dictionary mapping taxa to labels.
        """

        # All taxa above the species level, grouped by taxonomic level.
        self.taxa: list[str] = []

        # Maps each level to the range of `taxa` that belongs to that level.
        self._level_to_slice: dict[str, slice] = {}

        # Pairs of (label index, taxon index) for each ancestor of each label.
        pairs: list[tuple[int, int]] = []

        for level in ROLLUP_LEVELS:
            ancestors = [
                get_ancestor_at_level(label, level, taxonomy_map) for label in labels
            ]
            ancestors = [
                a.value if isinstance(a, Classification) else a for a in ancestors
            ]
            start = len(self.taxa)
            self.taxa.extend(sorted({a for a in ancestors if a}))
            self._level_to_slice[level] = slice(start, len(self.taxa))
            taxon_to_idx = {
                taxon: start + offset for offset, taxon in enumerate(self.taxa[start:])
            }
            pairs.extend(
                (label_idx, taxon_to_idx[a])
                for label_idx, a in enumerate(ancestors)
                if a
            )

        # Matrix with a 1 wherever a label (row) belongs to a taxon (column).
        self._membership = np.zeros((len(labels), len(self.taxa)), dtype=np.float32)
        for label_idx, taxon_idx in pairs:
            self._membership[label_idx, taxon_idx] = 1.0

    def compute(self, scores: np.ndarray) -> np.ndarray:
        """Computes rollup scores for a batch of crops.

        Args:
            scores:
                Array of shape (num_crops, num_labels) with the scores of all classifier
                labels.

        Returns:
            Array of shape (num_crops, num_taxa) with the rollup scores of all taxa, in
            the order of `self.taxa`.
        """

        return scores @ self._membership

    def to_dict(self, rollup_scores: np.ndarray, min_score: float) -> dict:
        """Converts the rollup scores of one crop to a compact format.

        This format is used in output files, and to pass rollup scores from the
        classifier to the ensemble.

        Args:
            rollup_scores:
                Array of rollup scores for one crop, in the order of `self.taxa`.
            min_score:
                Leave out taxa with rollup scores below this value.

        Returns:
            Dict with "classes" and "scores" lists, in decreasing order of scores.
        """

        indices = np.flatnonzero(rollup_scores >= min_score)
        indices = indices[np.argsort(-rollup_scores[indices], kind="stable")]
        return {
            "classes": [self.taxa[idx] for idx in indices],
            "scores": rollup_scores[indices].tolist(),
        }

    def group_by_level(self, rollup_scores: np.ndarray) -> dict[str, dict[str, float]]:
        """Converts the rollup scores of one crop to the format used by the rollup step.

        Args:
            rollup_scores:
                Array of rollup scores for one crop, in the order of `self.taxa`.

        Returns:
            Dict mapping each level in `ROLLUP_LEVELS` to a dict that maps taxa to
            rollup scores.
        """

        values = rollup_scores.tolist()
        return {
            level: dict(zip(self.taxa[level_slice], values[level_slice]))
            for level, level_slice in self._level_to_slice.items()
        }


def group_rollup_scores_by_level(rollup_scores: dict) -> dict[str, dict[str, float]]:
    """Converts compact rollup scores to the format used by the rollup step.

    Args:
        rollup_scores:
            Dict with "classes" and "scores" lists (see `RollupIndex.to_dict()`).

    Returns:
        Dict mapping each level in `ROLLUP_LEVELS` to a dict that maps taxa to rollup
        scores.
    """

    grouped: dict[str, dict[str, float]] = {level: {} for level in ROLLUP_LEVELS}
    for taxon, score in zip(rollup_scores["classes"], rollup_scores["scores"]):
        # Labels look like "uuid;class;order;family;genus;species;common name"; the last
        # non-empty taxonomic field determines the level.
        _, class_, order, family, genus, _, _ = taxon.split(";")
        if genus:
            level = "genus"
        elif family:
            level = "family"
        elif order:
            level = "order"
        elif class_:
            level = "class"
        else:
            level = "kingdom"
        grouped[level][taxon] = score
    return grouped
