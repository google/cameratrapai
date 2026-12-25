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

# pylint: disable=missing-module-docstring
# pylint: disable=redefined-outer-name

import numpy as np
import pytest

from speciesnet.constants import Classification
from speciesnet.constants import CLASSIFIER_ONLY_MIN_ROLLUP_SCORE
from speciesnet.constants import Detection
from speciesnet.constants import ROLLUP_THRESHOLD
from speciesnet.ensemble_prediction_combiner import combine_predictions
from speciesnet.geofence_utils import geofence_animal_classification
from speciesnet.geofence_utils import roll_up_labels_to_first_matching_level
from speciesnet.rollup_utils import group_rollup_scores_by_level
from speciesnet.rollup_utils import RollupIndex

# fmt: off
# pylint: disable=line-too-long

BLANK = "f1856211-cfb7-4a5b-9158-c0f72fd09ee6;;;;;;blank"
HUMAN = "990ae9dd-7a59-4344-afcb-1b7b21368000;mammalia;primates;hominidae;homo;sapiens;human"
HUMAN_FC = "mammalia;primates;hominidae;homo;sapiens"
LION = "ddf59264-185a-4d35-b647-2785792bdf54;mammalia;carnivora;felidae;panthera;leo;lion"
PANTHERA_GENUS = "fbb23d07-6677-43db-b650-f99ac452c50f;mammalia;carnivora;felidae;panthera;;panthera species"
PANTHERA_GENUS_FC = "mammalia;carnivora;felidae;panthera;"
FELIDAE_FAMILY = "df8514b0-10a5-411f-8ed6-0f415e8153a3;mammalia;carnivora;felidae;;;cat family"
FELIDAE_FAMILY_FC = "mammalia;carnivora;felidae;;"
CARNIVORA_ORDER = "eeeb5d26-2a47-4d01-a3de-10b33ec0aee4;mammalia;carnivora;;;;carnivorous mammal"
CARNIVORA_ORDER_FC = "mammalia;carnivora;;;"
MAMMALIA_CLASS = "f2d233e3-80e3-433d-9687-e29ecc7a467a;mammalia;;;;;mammal"
MAMMALIA_CLASS_FC = "mammalia;;;;"
ANIMAL_KINGDOM = "1f689929-883d-4dae-958c-3d57ab5b6c16;;;;;;animal"
ANIMAL_KINGDOM_FC = ";;;;"
PUMA = "9c564562-9429-405c-8529-04cff7752282;mammalia;carnivora;felidae;puma;concolor;puma"

BIRD = "b1352069-a39c-4a84-a949-60044271c0c1;aves;;;;;bird"
BIRD_FC = "aves;;;;"

# pylint: enable=line-too-long
# fmt: on

# Fake bird species, each in its own order, so their first common ancestor is "bird".
NUM_BIRD_SPECIES = 50
BIRD_SPECIES = [
    f"uuid{i};aves;order{i};family{i};genus{i};species{i};bird {i}"
    for i in range(NUM_BIRD_SPECIES)
]

LABELS = [BLANK, HUMAN, LION, PUMA, FELIDAE_FAMILY, BIRD, ANIMAL_KINGDOM] + BIRD_SPECIES


# Maps taxa to labels, for all of the labels above and their ancestors (fake orders,
# families and genera are intentionally left out).
@pytest.fixture
def taxonomy_map() -> dict:
    return {
        HUMAN_FC: HUMAN,
        PANTHERA_GENUS_FC: PANTHERA_GENUS,
        FELIDAE_FAMILY_FC: FELIDAE_FAMILY,
        CARNIVORA_ORDER_FC: CARNIVORA_ORDER,
        MAMMALIA_CLASS_FC: MAMMALIA_CLASS,
        BIRD_FC: BIRD,
        ANIMAL_KINGDOM_FC: ANIMAL_KINGDOM,
    }


@pytest.fixture
def index(taxonomy_map) -> RollupIndex:
    return RollupIndex(LABELS, taxonomy_map)


# Builds an array of scores for all labels, from a dict of non-zero scores.
def _scores(label_to_score: dict) -> np.ndarray:
    return np.array([[label_to_score.get(l, 0.0) for l in LABELS]], dtype=np.float32)


# Scores of a crop that is clearly a bird, but could be any one of many species.
def _spread_out_bird_scores() -> np.ndarray:
    scores = {label: 0.9 / NUM_BIRD_SPECIES for label in BIRD_SPECIES}
    return _scores({**scores, BLANK: 0.1})


class TestRollupUtils:
    """Tests for rollup scores."""

    # Verify that small rollup scores can only be left out of classifier-only output
    # because they can never be used for rollup.
    def test_constants(self) -> None:
        assert CLASSIFIER_ONLY_MIN_ROLLUP_SCORE < ROLLUP_THRESHOLD

    # Verify that the score of each taxon is the sum of the scores of all labels under
    # it, and that blanks don't contribute to any taxon.
    def test_compute(self, index) -> None:
        scores = _scores(
            {
                LION: 0.4,
                PUMA: 0.2,
                FELIDAE_FAMILY: 0.1,
                BIRD_SPECIES[7]: 0.1,
                BLANK: 0.2,
            }
        )
        by_level = index.group_by_level(index.compute(scores)[0])
        assert list(by_level) == ["genus", "family", "order", "class", "kingdom"]
        assert by_level["genus"] == {PANTHERA_GENUS: pytest.approx(0.4)}
        assert by_level["family"] == {FELIDAE_FAMILY: pytest.approx(0.7)}
        assert by_level["order"] == {CARNIVORA_ORDER: pytest.approx(0.7)}
        assert by_level["class"] == {
            MAMMALIA_CLASS: pytest.approx(0.7),
            BIRD: pytest.approx(0.1),
        }
        assert by_level["kingdom"] == {ANIMAL_KINGDOM: pytest.approx(0.8)}

    # Verify that small scores are left out *after* adding up the scores of all labels,
    # and that the format used in files can be converted back.
    def test_to_dict(self, index) -> None:
        # Every bird species has a score below the threshold.
        rollup_scores = index.compute(
            _scores({**{label: 0.018 for label in BIRD_SPECIES}, LION: 0.015})
        )[0]
        output = index.to_dict(rollup_scores, min_score=0.02)
        assert output == {
            "classes": [ANIMAL_KINGDOM, BIRD],
            "scores": [pytest.approx(0.915), pytest.approx(0.9)],
        }
        assert all(isinstance(score, float) for score in output["scores"])
        # Labels must be plain strings, not enum values.
        assert not any(isinstance(label, Classification) for label in output["classes"])

        everything = index.to_dict(rollup_scores, min_score=0.0)
        assert group_rollup_scores_by_level(everything) == index.group_by_level(
            rollup_scores
        )

    # Verify that a crop whose scores are spread over many bird species is rolled up to
    # "bird", which isn't possible based on just the top five classes.
    def test_spread_out_scores(self, index, taxonomy_map) -> None:
        scores = _spread_out_bird_scores()
        rollup_scores = index.compute(scores)[0]
        top5 = np.argsort(-scores[0], kind="stable")[1:6]
        classifications = {
            "classes": [LABELS[idx] for idx in top5],
            "scores": scores[0][top5].tolist(),
        }

        def _combine(classifications):
            return combine_predictions(
                classifications_list=[classifications],
                detections=[{"label": Detection.ANIMAL, "conf": 0.9}],
                country=None,
                admin1_region=None,
                taxonomy_map=taxonomy_map,
                geofence_map={},
                enable_geofence=False,
                geofence_fn=geofence_animal_classification,
                roll_up_fn=roll_up_labels_to_first_matching_level,
            )[0]

        assert _combine(classifications)["class"] == ANIMAL_KINGDOM

        # The result is the same with and without a trip through an output file.
        from_file = index.to_dict(rollup_scores, CLASSIFIER_ONLY_MIN_ROLLUP_SCORE)
        for by_level in [
            index.group_by_level(rollup_scores),
            group_rollup_scores_by_level(from_file),
        ]:
            assert _combine({**classifications, "rollup_scores": by_level}) == {
                "class": BIRD,
                "score": pytest.approx(0.9),
                "source": "classifier+rollup_to_class",
            }

    # Verify that leaving out rollup scores below `ROLLUP_THRESHOLD` (as full runs do to
    # save memory) has no impact on predictions, with and without geofencing, especially
    # when scores are close to the thresholds used by the ensemble. This test fails if
    # the ensemble ever starts geofencing animals with a top score that is lower than
    # `ROLLUP_THRESHOLD`.
    @pytest.mark.parametrize("enable_geofence", [False, True])
    def test_leaving_out_low_scores(self, index, taxonomy_map, enable_geofence) -> None:
        # Nothing is allowed in the USA, except for mammals and "animal".
        taxonomy_map = {
            **taxonomy_map,
            **{";".join(label.split(";")[1:6]): label for label in [LION, PUMA]},
        }
        geofence_map = {
            taxa: {"allow": {"KEN": []}}
            for taxa in taxonomy_map
            if taxa not in {MAMMALIA_CLASS_FC, ANIMAL_KINGDOM_FC}
        }

        rng = np.random.default_rng(0)
        sources = set()
        for _ in range(3000):
            # Pick a top score and spread what is left over a few other labels.
            top_score = rng.choice([0.5, ROLLUP_THRESHOLD, 0.8]) + rng.choice(
                [-0.1, -1e-7, 0.0, 1e-7, 0.05, 0.1]
            )
            top, *others = rng.choice(len(LABELS), size=6, replace=False)
            scores = np.zeros((1, len(LABELS)), dtype=np.float32)
            scores[0, top] = top_score
            scores[0, others] = rng.dirichlet(np.full(5, 0.3)) * (1 - top_score)

            detection = {"label": Detection.ANIMAL, "conf": rng.choice([0.1, 0.3, 0.9])}
            order = np.argsort(-scores[0], kind="stable")[:5]
            rollup_scores = index.compute(scores)[0]
            results = [
                combine_predictions(
                    classifications_list=[
                        {
                            "classes": [LABELS[idx] for idx in order],
                            "scores": scores[0][order].tolist(),
                            "rollup_scores": by_level,
                        }
                    ],
                    detections=[detection],
                    country="USA",
                    admin1_region=None,
                    taxonomy_map=taxonomy_map,
                    geofence_map=geofence_map,
                    enable_geofence=enable_geofence,
                    geofence_fn=geofence_animal_classification,
                    roll_up_fn=roll_up_labels_to_first_matching_level,
                )[0]
                for by_level in [
                    index.group_by_level(rollup_scores),
                    group_rollup_scores_by_level(
                        index.to_dict(rollup_scores, ROLLUP_THRESHOLD)
                    ),
                ]
            ]
            assert results[0] == results[1]
            sources.add(results[0]["source"])

        # Make sure that the interesting cases were covered.
        assert {"classifier", "classifier+rollup_to_class", "detector"} <= sources
        assert "classifier+geofence+rollup_failed" not in sources
        assert ("classifier+geofence+rollup_to_class" in sources) == enable_geofence

    # Verify that geofencing uses rollup scores, skips taxa that aren't allowed, and
    # that species-level rollup still works when rollup scores are provided.
    def test_geofencing(self, index, taxonomy_map) -> None:
        scores = _scores({LION: 0.7, PUMA: 0.1, BIRD: 0.2})
        by_level = index.group_by_level(index.compute(scores)[0])
        kwargs = {
            "labels": [LION],
            "scores": [0.7],
            "country": "USA",
            "admin1_region": None,
            "taxonomy_map": {**taxonomy_map, ";".join(LION.split(";")[1:6]): LION},
            "geofence_map": {
                ";".join(LION.split(";")[1:6]): {"allow": {"KEN": []}},
                FELIDAE_FAMILY_FC: {"allow": {"KEN": []}},
            },
            "rollup_scores": by_level,
        }
        assert geofence_animal_classification(enable_geofence=True, **kwargs) == (
            CARNIVORA_ORDER,
            pytest.approx(0.8),
            "classifier+geofence+rollup_to_order",
        )
        assert roll_up_labels_to_first_matching_level(
            target_taxonomy_levels=["species", "genus"],
            non_blank_threshold=0.65,
            enable_geofence=False,
            **kwargs,
        ) == (LION, 0.7, "classifier+rollup_to_species")
