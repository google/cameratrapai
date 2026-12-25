# Copyright 2024 Google LLC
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
# pylint: disable=protected-access

import warnings

import numpy as np
import pytest

from speciesnet.constants import Classification
from speciesnet.ensemble import SpeciesNetEnsemble
from speciesnet.taxonomy_utils import get_ancestor_at_level
from speciesnet.utils import whole_image_detection

# fmt: off
# pylint: disable=line-too-long

BLANK = "f1856211-cfb7-4a5b-9158-c0f72fd09ee6;;;;;;blank"
BLANK_FC = ";;;;"
HUMAN = "990ae9dd-7a59-4344-afcb-1b7b21368000;mammalia;primates;hominidae;homo;sapiens;human"
HUMAN_FC = "mammalia;primates;hominidae;homo;sapiens"
VEHICLE = "e2895ed5-780b-48f6-8a11-9e27cb594511;;;;;;vehicle"
VEHICLE_FC = ";;;;"

LION = "ddf59264-185a-4d35-b647-2785792bdf54;mammalia;carnivora;felidae;panthera;leo;lion"
LION_FC = "mammalia;carnivora;felidae;panthera;leo"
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

BROWN_BEAR = "330bb1e9-84d6-4e41-afa9-938aee17ea29;mammalia;carnivora;ursidae;ursus;arctos;brown bear"
BROWN_BEAR_FC = "mammalia;carnivora;ursidae;ursus;arctos"
POLAR_BEAR = "e7f83bf6-df2c-4ce0-97fc-2f233df23ec4;mammalia;carnivora;ursidae;ursus;maritimus;polar bear"
POLAR_BEAR_FC = "mammalia;carnivora;ursidae;ursus;maritimus"
GIANT_PANDA = "85662682-67c1-4ecb-ba05-ba12e2df6b65;mammalia;carnivora;ursidae;ailuropoda;melanoleuca;giant panda"
GIANT_PANDA_FC = "mammalia;carnivora;ursidae;ailuropoda;melanoleuca"
URSUS_GENUS = "5a0f5e3f-c634-4b86-910a-b105cb526a24;mammalia;carnivora;ursidae;ursus;;ursus species"
URSUS_GENUS_FC = "mammalia;carnivora;ursidae;ursus;"
URSIDAE_FAMILY = "ec1a70f4-41c0-4aba-9150-292fb2b7a324;mammalia;carnivora;ursidae;;;bear family"
URSIDAE_FAMILY_FC = "mammalia;carnivora;ursidae;;"

PUMA = "9c564562-9429-405c-8529-04cff7752282;mammalia;carnivora;felidae;puma;concolor;puma"
PUMA_FC = "mammalia;carnivora;felidae;puma;concolor"
SAND_CAT = "e588253d-d61d-4149-a96c-8c245927a80f;mammalia;carnivora;felidae;felis;margarita;sand cat"
SAND_CAT_FC = "mammalia;carnivora;felidae;felis;margarita"
DOMESTIC_DOG = "3d80f1d6-b1df-4966-9ff4-94053c7a902a;mammalia;carnivora;canidae;canis;familiaris;domestic dog"

# pylint: enable=line-too-long
# fmt: on


class TestEnsemble:
    """Tests for the ensemble component."""

    # The ensemble component of the model under test.
    @pytest.fixture(scope="class")
    def ensemble(self, model_name: str) -> SpeciesNetEnsemble:
        return SpeciesNetEnsemble(model_name)

    # The ensemble, with a small taxonomy map and geofence map swapped in.
    @pytest.fixture
    def mock_ensemble(self, monkeypatch, ensemble) -> SpeciesNetEnsemble:
        taxonomy_map = {
            BLANK_FC: BLANK,
            HUMAN_FC: HUMAN,
            VEHICLE_FC: VEHICLE,
            LION_FC: LION,
            PANTHERA_GENUS_FC: PANTHERA_GENUS,
            FELIDAE_FAMILY_FC: FELIDAE_FAMILY,
            CARNIVORA_ORDER_FC: CARNIVORA_ORDER,
            MAMMALIA_CLASS_FC: MAMMALIA_CLASS,
            ANIMAL_KINGDOM_FC: ANIMAL_KINGDOM,
            BROWN_BEAR_FC: BROWN_BEAR,
            POLAR_BEAR_FC: POLAR_BEAR,
            GIANT_PANDA_FC: GIANT_PANDA,
            URSUS_GENUS_FC: URSUS_GENUS,
            URSIDAE_FAMILY_FC: URSIDAE_FAMILY,
        }
        monkeypatch.setattr(ensemble, "taxonomy_map", taxonomy_map)

        geofence_map = {
            LION_FC: {
                "allow": {
                    "KEN": [],
                    "TZA": [],
                }
            },
            PANTHERA_GENUS_FC: {
                "allow": {
                    "KEN": [],
                    "TZA": [],
                    "USA": ["AK", "CA"],
                }
            },
            FELIDAE_FAMILY_FC: {
                "allow": {
                    "FRA": [],
                    "KEN": [],
                    "TZA": [],
                    "USA": [],
                },
                "block": {
                    "FRA": [],
                    "USA": ["NY"],
                },
            },
            SAND_CAT_FC: {
                "block": {
                    "AUS": [],
                },
            },
            URSIDAE_FAMILY_FC: {
                "block": {
                    "GBR": [],
                },
            },
        }
        monkeypatch.setattr(ensemble, "geofence_map", geofence_map)

        return ensemble

    # The same mocked ensemble, with geofencing disabled.
    @pytest.fixture
    def mock_ensemble_no_geofence(
        self, monkeypatch, mock_ensemble
    ) -> SpeciesNetEnsemble:
        monkeypatch.setattr(mock_ensemble, "enable_geofence", False)
        return mock_ensemble

    # The ensemble, with a fake prediction combiner that reports which detection each
    # classification was paired with.
    @pytest.fixture
    def mock_ensemble2(self, monkeypatch, ensemble) -> SpeciesNetEnsemble:

        # Fake combiner: returns each top class and score, with the paired detection as
        # the source.
        def prediction_combiner_mock(
            classifications_list: list[dict],
            detections: list[dict],
            *args,
            **kwargs,
        ) -> list[dict]:
            del args  # Unused.
            del kwargs  # Unused.
            assert len(classifications_list) == len(detections)
            # Report the detection each classification was paired with as the source.
            return [
                {
                    "class": classifications["classes"][0],
                    "score": classifications["scores"][0],
                    "source": "mock:" + det["label"] + ":" + str(det["conf"]),
                }
                for classifications, det in zip(classifications_list, detections)
            ]

        monkeypatch.setattr(
            ensemble,
            "prediction_combiner",
            prediction_combiner_mock,
        )
        return ensemble

    # Verify that combine() assembles each image's result correctly, including component
    # failures, previously computed predictions and whole-image classifications.
    def test_combine(self, mock_ensemble2) -> None:

        expected_model_version = mock_ensemble2.model_info.version

        human_det = {
            "category": "2",
            "label": "human",
            "conf": 0.7,
            "bbox": [0.1, 0.2, 0.3, 0.4],
        }
        animal_det = {
            "category": "1",
            "label": "animal",
            "conf": 0.5,
            "bbox": [0.0, 0.1, 0.2, 0.3],
        }
        low_conf_det = {
            "category": "1",
            "label": "animal",
            "conf": 0.05,
            "bbox": [0.5, 0.5, 0.1, 0.1],
        }
        whole_image_det = whole_image_detection()

        filepaths = [
            "a.jpg",
            "b.jpg",
            "c.jpg",
            "d.jpg",
            "e.jpg",
            "f.jpg",
            "g.jpg",
        ]
        classifier_results = {
            "b.jpg": {
                "filepath": "b.jpg",
                "failures": ["CLASSIFIER"],
            },
            "c.jpg": {
                "filepath": "c.jpg",
                "detections": [
                    {
                        **animal_det,
                        "raw_classifications": {
                            "classes": ["X", "Y", "Z"],
                            "scores": [0.5, 0.3, 0.2],
                        },
                        "rollup_scores": {"classes": [], "scores": []},
                    }
                ],
            },
            "d.jpg": {
                "filepath": "d.jpg",
                "detections": [
                    {
                        **human_det,
                        "raw_classifications": {
                            "classes": ["R", "S", "T"],
                            "scores": [0.7, 0.2, 0.1],
                        },
                        "rollup_scores": {"classes": [], "scores": []},
                    }
                ],
            },
            "e.jpg": {
                "filepath": "e.jpg",
                "detections": [
                    {
                        **human_det,
                        "raw_classifications": {
                            "classes": ["K", "L", "M"],
                            "scores": [0.9, 0.1, 0.0],
                            "target_classes": ["T1"],
                            "target_logits": [1.5],
                        },
                        "rollup_scores": {"classes": [], "scores": []},
                    },
                    low_conf_det,
                ],
            },
            "g.jpg": {
                "filepath": "g.jpg",
                "detections": [
                    {
                        **whole_image_det,
                        "raw_classifications": {
                            "classes": ["W", "V", "U"],
                            "scores": [0.6, 0.3, 0.1],
                        },
                        "rollup_scores": {"classes": [], "scores": []},
                    }
                ],
            },
        }
        detector_results = {
            "a.jpg": {
                "filepath": "a.jpg",
                "failures": ["DETECTOR"],
            },
            "b.jpg": {
                "filepath": "b.jpg",
                "detections": [animal_det],
            },
            "d.jpg": {
                "filepath": "d.jpg",
                "detections": [human_det],
            },
            "e.jpg": {
                "filepath": "e.jpg",
                "detections": [human_det, low_conf_det],
            },
            "f.jpg": {
                "filepath": "f.jpg",
                "detections": [],
            },
            "g.jpg": {
                "filepath": "g.jpg",
                "detections": [human_det, animal_det],
            },
        }
        geolocation_results = {
            "a.jpg": {
                "country": "COUNTRY_A",
            },
            "b.jpg": {
                "country": "COUNTRY_B",
            },
            "c.jpg": {
                "country": "COUNTRY_C",
            },
            "e.jpg": {
                "country": "COUNTRY_E",
            },
            "f.jpg": {
                "country": "COUNTRY_F",
            },
            "g.jpg": {
                "country": "COUNTRY_G",
            },
        }
        partial_predictions = {
            "f.jpg": {
                "filepath": "f.jpg",
                "detections": [],
                "model_version": expected_model_version,
            },
        }

        assert mock_ensemble2.combine(
            filepaths,
            classifier_results,
            detector_results,
            geolocation_results,
            partial_predictions,
            max_classifications_per_detection=2,
        ) == [
            {
                "filepath": "a.jpg",
                "failures": ["CLASSIFIER", "DETECTOR"],
                "country": "COUNTRY_A",
                "model_version": expected_model_version,
            },
            {
                "filepath": "b.jpg",
                "failures": ["CLASSIFIER"],
                "country": "COUNTRY_B",
                "detections": [animal_det],
                "model_version": expected_model_version,
            },
            {
                "filepath": "c.jpg",
                "failures": ["DETECTOR"],
                "country": "COUNTRY_C",
                "model_version": expected_model_version,
            },
            {
                "filepath": "d.jpg",
                "failures": ["GEOLOCATION"],
                "detections": [
                    {
                        **human_det,
                        "raw_classifications": {
                            "classes": ["R", "S"],
                            "scores": [0.7, 0.2],
                        },
                        "processed_classification": {
                            "class": "R",
                            "score": 0.7,
                            "source": "mock:human:0.7",
                        },
                    }
                ],
                "model_version": expected_model_version,
            },
            {
                "filepath": "e.jpg",
                "country": "COUNTRY_E",
                "detections": [
                    {
                        **human_det,
                        "raw_classifications": {
                            "classes": ["K", "L"],
                            "scores": [0.9, 0.1],
                            "target_classes": ["T1"],
                            "target_logits": [1.5],
                        },
                        "processed_classification": {
                            "class": "K",
                            "score": 0.9,
                            "source": "mock:human:0.7",
                        },
                    },
                    low_conf_det,
                ],
                "model_version": expected_model_version,
            },
            {
                "filepath": "f.jpg",
                "detections": [],
                "model_version": expected_model_version,
            },
            {
                "filepath": "g.jpg",
                "country": "COUNTRY_G",
                "detections": [
                    {
                        **whole_image_det,
                        "raw_classifications": {
                            "classes": ["W", "V"],
                            "scores": [0.6, 0.3],
                        },
                        # Ensembled with the top detection from the detector.
                        "processed_classification": {
                            "class": "W",
                            "score": 0.6,
                            "source": "mock:human:0.7",
                        },
                    },
                    human_det,
                    animal_det,
                ],
                "model_version": expected_model_version,
            },
        ]

    # Verify that max_classifications_per_detection limits the reported raw classes,
    # without modifying the inputs.
    def test_combine_max_classifications_per_detection(self, mock_ensemble2) -> None:
        classifier_results = {
            "a.jpg": {
                "filepath": "a.jpg",
                "detections": [
                    {
                        "category": "1",
                        "label": "animal",
                        "conf": 0.9,
                        "bbox": [0.1, 0.2, 0.3, 0.4],
                        "raw_classifications": {
                            "classes": ["A", "B", "C"],
                            "scores": [0.6, 0.3, 0.1],
                        },
                        "rollup_scores": {"classes": [], "scores": []},
                    }
                ],
            }
        }
        detector_results = {
            "a.jpg": {
                "filepath": "a.jpg",
                "detections": [
                    {
                        "category": "1",
                        "label": "animal",
                        "conf": 0.9,
                        "bbox": [0.1, 0.2, 0.3, 0.4],
                    }
                ],
            }
        }
        geolocation_results = {"a.jpg": {"country": "USA"}}

        for max_classifications, expected_classes in [
            (1, ["A"]),
            (2, ["A", "B"]),
            (None, ["A", "B", "C"]),
        ]:
            result = mock_ensemble2.combine(
                filepaths=["a.jpg"],
                classifier_results=classifier_results,
                detector_results=detector_results,
                geolocation_results=geolocation_results,
                max_classifications_per_detection=max_classifications,
            )[0]
            raw = result["detections"][0]["raw_classifications"]
            assert raw["classes"] == expected_classes
            assert len(raw["scores"]) == len(expected_classes)

        # Inputs must not be modified.
        assert classifier_results["a.jpg"]["detections"][0]["raw_classifications"][
            "classes"
        ] == ["A", "B", "C"]

    # Verify that combine() fails when the classified detections don't match the
    # detector's detections.
    def test_combine_mismatched_detections(self, mock_ensemble2) -> None:
        classifier_results = {
            "a.jpg": {
                "filepath": "a.jpg",
                "detections": [
                    {
                        "category": "1",
                        "label": "animal",
                        "conf": 0.9,
                        "bbox": [0.1, 0.2, 0.3, 0.4],
                        "raw_classifications": {"classes": ["A"], "scores": [0.6]},
                    }
                ],
            }
        }
        detector_results = {
            "a.jpg": {
                "filepath": "a.jpg",
                "detections": [
                    {
                        "category": "1",
                        "label": "animal",
                        "conf": 0.9,
                        "bbox": [0.5, 0.6, 0.1, 0.1],
                    }
                ],
            }
        }
        with pytest.raises(ValueError):
            mock_ensemble2.combine(
                filepaths=["a.jpg"],
                classifier_results=classifier_results,
                detector_results=detector_results,
                geolocation_results={"a.jpg": {"country": "USA"}},
            )

    def test_combine_multiple_crops(self, ensemble) -> None:
        """Test ensembling multiple classified detections using the real combiner."""

        filepath = "test_data/human_and_dog.jpg"
        detections = [
            {
                "category": "2",
                "label": "human",
                "conf": 0.94,
                "bbox": [0.6964, 0.3965, 0.0771, 0.2521],
            },
            {
                "category": "1",
                "label": "animal",
                "conf": 0.90,
                "bbox": [0.5229, 0.5646, 0.1307, 0.0965],
            },
            {
                "category": "1",
                "label": "animal",
                "conf": 0.12,
                "bbox": [0.1, 0.1, 0.05, 0.05],
            },
            {
                "category": "1",
                "label": "animal",
                "conf": 0.02,
                "bbox": [0.2, 0.2, 0.05, 0.05],
            },
        ]
        raw_classifications = [
            {
                "classes": [HUMAN, Classification.BLANK, DOMESTIC_DOG],
                "scores": [0.99, 0.005, 0.005],
            },
            {
                "classes": [DOMESTIC_DOG, Classification.BLANK, HUMAN],
                "scores": [0.95, 0.04, 0.01],
            },
            {
                "classes": [Classification.BLANK, DOMESTIC_DOG, HUMAN],
                "scores": [0.999, 0.0005, 0.0005],
            },
        ]
        classified_detections = [
            {
                **det,
                "raw_classifications": raw,
                "rollup_scores": {"classes": [], "scores": []},
            }
            for det, raw in zip(detections, raw_classifications)
        ] + detections[len(raw_classifications) :]

        res = ensemble.combine(
            filepaths=[filepath],
            classifier_results={
                filepath: {"filepath": filepath, "detections": classified_detections}
            },
            detector_results={
                filepath: {"filepath": filepath, "detections": detections}
            },
            geolocation_results={filepath: {"country": "USA"}},
            max_classifications_per_detection=2,
        )[0]
        output_detections = res["detections"]

        # Detections keep their original order, each with its own classifications,
        # even though the blank detection gets the highest processed score.
        assert [det["bbox"] for det in output_detections] == [
            det["bbox"] for det in detections
        ]
        processed = [det.get("processed_classification") for det in output_detections]
        assert processed[0]["class"] == HUMAN
        assert processed[0]["source"] == "detector"
        assert processed[1]["class"] == DOMESTIC_DOG
        assert processed[1]["source"] == "classifier"
        assert processed[2]["class"] == Classification.BLANK
        assert processed[3] is None
        assert "raw_classifications" not in output_detections[3]

        # Raw classifications are limited to the requested number of classes.
        assert output_detections[0]["raw_classifications"]["classes"] == [
            HUMAN,
            Classification.BLANK,
        ]

    # Verify that combine() uses rollup scores in both of the formats it accepts,
    # doesn't report them, and rejects older classifier results that don't include them.
    def test_combine_rollup_scores(self, ensemble) -> None:
        det = {"category": "1", "label": "animal", "conf": 0.9, "bbox": [0, 0, 1, 1]}
        raw = {"classes": [LION, BROWN_BEAR], "scores": [0.2, 0.1]}
        scores = np.zeros(len(ensemble.rollup_index.taxa), dtype=np.float32)
        scores[ensemble.rollup_index.taxa.index(CARNIVORA_ORDER)] = 0.7
        in_memory = {"raw_classifications": raw, "rollup_scores": scores}
        from_file = {
            "raw_classifications": raw,
            "rollup_scores": {"classes": [CARNIVORA_ORDER], "scores": [0.7]},
        }

        def _combine(fields: dict) -> dict:
            return ensemble.combine(
                filepaths=["a.jpg"],
                classifier_results={
                    "a.jpg": {"filepath": "a.jpg", "detections": [{**det, **fields}]}
                },
                detector_results={"a.jpg": {"filepath": "a.jpg", "detections": [det]}},
                geolocation_results={"a.jpg": {}},
            )[0]["detections"][0]

        for fields in [in_memory, from_file]:
            result = _combine(fields)
            assert "rollup_scores" not in result
            assert result["processed_classification"] == {
                "class": CARNIVORA_ORDER,
                "score": pytest.approx(0.7),
                "source": "classifier+rollup_to_order",
            }

        with pytest.raises(RuntimeError, match="older version"):
            _combine({"raw_classifications": raw})

    # Verify that the taxonomy map handles the special labels correctly (classifier
    # labels whose ancestors are missing from it only produce a warning).
    def test_complete_taxonomy(self, ensemble) -> None:

        missing_ancestors = set()

        taxonomy_levels = {
            "kingdom": 0,
            "class": 1,
            "order": 2,
            "family": 3,
            "genus": 4,
            "species": 5,
        }

        # Returns the taxonomy part of a label (class through species).
        def _taxa_from_label(label: str) -> str:
            return ";".join(label.split(";")[1:6])

        # Returns the index of the most specific taxonomic level in a label.
        def _level_idx_from_label(label: str) -> int:
            label_parts = label.split(";")
            for idx in range(5, 0, -1):
                if label_parts[idx]:
                    return idx
            return 0

        # Returns the taxonomy string of a label's ancestor at the given level.
        def _ancestor_from_label(label: str, level_idx: int) -> str:
            label_parts = label.split(";")
            return ";".join(label_parts[1 : level_idx + 1]) + (";" * (5 - level_idx))

        with open(
            ensemble.model_info.classifier_labels, mode="r", encoding="utf-8"
        ) as fp:
            classifier_labels = [line.strip() for line in fp.readlines()]

        for label in [Classification.HUMAN, Classification.ANIMAL]:
            taxa = _taxa_from_label(label)
            assert taxa in ensemble.taxonomy_map
            assert ensemble.taxonomy_map[taxa] == label
        for label in [Classification.UNKNOWN]:
            taxa = _taxa_from_label(label)
            assert taxa not in ensemble.taxonomy_map

        for label in classifier_labels:
            if label in [
                Classification.BLANK,
                Classification.VEHICLE,
                Classification.UNKNOWN,
            ]:
                continue

            max_level_idx = _level_idx_from_label(label)

            for taxonomy_level, taxonomy_level_idx in taxonomy_levels.items():
                ancestor = get_ancestor_at_level(
                    label, taxonomy_level, ensemble.taxonomy_map
                )
                if taxonomy_level_idx <= max_level_idx:
                    if not ancestor:
                        missing_ancestors.add(
                            _ancestor_from_label(label, taxonomy_level_idx)
                        )
                else:
                    assert ancestor is None

        if missing_ancestors:
            warnings.warn(
                UserWarning(
                    "Missing from taxonomy: \n" + "\n".join(sorted(missing_ancestors))
                )
            )

    # Verify that the geofence map covers humans but not the other special labels
    # (classifier labels whose ancestors are missing from it only produce a warning).
    def test_complete_geofence(self, ensemble) -> None:

        missing_ancestors = set()

        # Returns the taxonomy part of a label (class through species).
        def _taxa_from_label(label: str) -> str:
            return ";".join(label.split(";")[1:6])

        # Returns the taxonomy string of a label's ancestor at the given level.
        def _ancestor_from_label(label: str, level_idx: int) -> str:
            label_parts = label.split(";")
            return ";".join(label_parts[1 : level_idx + 1]) + (";" * (5 - level_idx))

        with open(
            ensemble.model_info.classifier_labels, mode="r", encoding="utf-8"
        ) as fp:
            classifier_labels = [line.strip() for line in fp.readlines()]

        for label in [
            Classification.BLANK,
            Classification.ANIMAL,
            Classification.VEHICLE,
            Classification.UNKNOWN,
        ]:
            taxa = _taxa_from_label(label)
            assert taxa not in ensemble.geofence_map

        for label in [Classification.HUMAN]:
            taxa = _taxa_from_label(label)
            assert taxa in ensemble.geofence_map

        for label in classifier_labels:
            if label in [
                Classification.BLANK,
                Classification.ANIMAL,
                Classification.VEHICLE,
                Classification.UNKNOWN,
            ]:
                continue

            for level_idx in range(1, 6):
                ancestor = _ancestor_from_label(label, level_idx)
                if ancestor not in ensemble.geofence_map:
                    missing_ancestors.add(ancestor)

        if missing_ancestors:
            warnings.warn(
                UserWarning(
                    "Missing from geofence: \n" + "\n".join(sorted(missing_ancestors))
                )
            )
