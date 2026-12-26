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

import json
import logging
import queue
import threading
from typing import Any, Optional
from unittest import mock

import numpy as np
import pytest

from speciesnet.constants import CLASSIFIER_ONLY_MIN_ROLLUP_SCORE
from speciesnet.constants import DEFAULT_MAX_CLASSIFICATIONS_PER_DETECTION
from speciesnet.constants import DEFAULT_MAX_MULTI_PROCESS_WORKERS
from speciesnet.constants import Failure
from speciesnet.constants import FORMAT_VERSION
from speciesnet.constants import ROLLUP_THRESHOLD
from speciesnet.ensemble import SpeciesNetEnsemble
from speciesnet.ensemble_prediction_combiner import combine_predictions
from speciesnet.multiprocessing import _run_detector
from speciesnet.multiprocessing import SpeciesNet
from speciesnet.utils import PreprocessedImage

# fmt: off
# pylint: disable=line-too-long

HUMAN = "990ae9dd-7a59-4344-afcb-1b7b21368000;mammalia;primates;hominidae;homo;sapiens;human"
DOMESTIC_DOG = "3d80f1d6-b1df-4966-9ff4-94053c7a902a;mammalia;carnivora;canidae;canis;familiaris;domestic dog"
PLAINS_ZEBRA = "dd39bbd5-077c-482e-9d33-bd176116c870;mammalia;perissodactyla;equidae;equus;quagga;plains zebra"
THOMSONS_GAZELLE = "dc5dbe17-a8ca-40a6-ac6a-3b6b1d63e6d6;mammalia;artiodactyla;bovidae;eudorcas;thomsonii;thomson's gazelle"

# pylint: enable=line-too-long
# fmt: on


# Recursively asserts that two nested dicts/lists are equal, within numeric tolerances.
def assert_approx_objs(
    obj1: Any,
    obj2: Any,
    rtol: Optional[float] = None,  # Relative tolerance.
    atol: Optional[float] = None,  # Absolute tolerance.
) -> None:
    if isinstance(obj1, dict) and isinstance(obj2, dict):
        assert set(obj1.keys()) == set(obj2.keys())
        for key in obj1.keys():
            assert_approx_objs(obj1[key], obj2[key], rtol=rtol, atol=atol)
    elif isinstance(obj1, list) and isinstance(obj2, list):
        assert len(obj1) == len(obj2)
        for item1, item2 in zip(obj1, obj2):
            assert_approx_objs(item1, item2, rtol=rtol, atol=atol)
    else:
        assert obj1 == pytest.approx(obj2, rel=rtol, abs=atol)


# Test instances, including some images that can't be loaded.
@pytest.fixture(name="instances_dict")
def fx_instances_dict() -> dict:
    with open("test_data/instances_with_errors.json", mode="r", encoding="utf-8") as fp:
        return json.load(fp)


class TestSingleProcess:
    """Tests for single-process inference."""

    # A SpeciesNet model loaded in the current process (no multiprocessing).
    @pytest.fixture(scope="class")
    def model(self, model_name: str) -> SpeciesNet:
        return SpeciesNet(model_name)

    # Verify that full-pipeline predictions match between single-thread and multi-thread
    # modes.
    @pytest.mark.slow
    def test_predict(self, request, instances_dict, model) -> None:
        predictions_dict1 = model.predict(
            instances_dict=instances_dict, run_mode="single_thread", progress_bars=True
        )
        predictions_dict2 = model.predict(
            instances_dict=instances_dict, run_mode="multi_thread", progress_bars=True
        )
        assert predictions_dict1
        assert predictions_dict2
        assert_approx_objs(predictions_dict1, predictions_dict2, atol=2e-3)
        logging.info("Predictions (%s): %s", request.node.name, predictions_dict1)

    # Verify that classifier-only inference (with no detections passed in) returns
    # results.
    def test_classify(self, request, instances_dict, model) -> None:
        predictions_dict = model.classify(
            instances_dict=instances_dict, run_mode="multi_thread", progress_bars=True
        )
        assert predictions_dict
        logging.info("Classifications (%s): %s", request.node.name, predictions_dict)

    # Verify that detector-only inference in multi-thread mode returns results.
    @pytest.mark.slow
    def test_detect(self, request, instances_dict, model) -> None:
        predictions_dict = model.detect(
            instances_dict=instances_dict, run_mode="multi_thread", progress_bars=True
        )
        assert predictions_dict
        logging.info("Detections (%s): %s", request.node.name, predictions_dict)

    # Verify that ensembling with no stored classifications/detections returns results.
    def test_ensemble_from_past_runs(self, request, instances_dict, model) -> None:
        predictions_dict = model.ensemble_from_past_runs(
            instances_dict=instances_dict, progress_bars=True
        )
        assert predictions_dict
        logging.info("Ensemble results (%s): %s", request.node.name, predictions_dict)


class TestMultiProcess:
    """Tests for multi-process inference."""

    # A SpeciesNet model hosted in a manager process, so worker processes can share it.
    @pytest.fixture(scope="class")
    def model(self, model_name: str) -> SpeciesNet:
        return SpeciesNet(model_name, multiprocessing=True)

    # Verify that full-pipeline predictions match between multi-thread and multi-process
    # modes.
    def test_predict(self, request, instances_dict, model) -> None:
        predictions_dict1 = model.predict(
            instances_dict=instances_dict, run_mode="multi_thread", progress_bars=True
        )
        predictions_dict2 = model.predict(
            instances_dict=instances_dict, run_mode="multi_process", progress_bars=True
        )
        assert predictions_dict1
        assert predictions_dict2
        assert_approx_objs(predictions_dict1, predictions_dict2, atol=2e-3)
        logging.info("Predictions (%s): %s", request.node.name, predictions_dict1)

    # Verify that full-pipeline predictions don't depend on the classifier batch size.
    @pytest.mark.slow
    def test_batch_predict(self, request, instances_dict, model) -> None:
        predictions_dict1 = model.predict(
            instances_dict=instances_dict, batch_size=1, progress_bars=True
        )
        predictions_dict2 = model.predict(
            instances_dict=instances_dict, batch_size=4, progress_bars=True
        )
        predictions_dict3 = model.predict(
            instances_dict=instances_dict, batch_size=7, progress_bars=True
        )
        assert predictions_dict1
        assert predictions_dict2
        assert predictions_dict3
        assert_approx_objs(predictions_dict1, predictions_dict2, atol=2e-3)
        assert_approx_objs(predictions_dict1, predictions_dict3, atol=2e-3)
        logging.info("Predictions (%s): %s", request.node.name, predictions_dict1)

    # Verify that classifier-only predictions match between multi-thread and
    # multi-process modes.
    @pytest.mark.slow
    def test_classify(self, request, instances_dict, model) -> None:
        predictions_dict1 = model.classify(
            instances_dict=instances_dict, run_mode="multi_thread", progress_bars=True
        )
        predictions_dict2 = model.classify(
            instances_dict=instances_dict, run_mode="multi_process", progress_bars=True
        )
        assert predictions_dict1
        assert predictions_dict2
        assert_approx_objs(predictions_dict1, predictions_dict2, atol=2e-3)
        logging.info("Classifications (%s): %s", request.node.name, predictions_dict1)

    # Verify that classifier-only predictions don't depend on the batch size.
    @pytest.mark.slow
    def test_batch_classify(self, request, instances_dict, model) -> None:
        predictions_dict1 = model.classify(
            instances_dict=instances_dict, batch_size=1, progress_bars=True
        )
        predictions_dict2 = model.classify(
            instances_dict=instances_dict, batch_size=4, progress_bars=True
        )
        predictions_dict3 = model.classify(
            instances_dict=instances_dict, batch_size=7, progress_bars=True
        )
        assert predictions_dict1
        assert predictions_dict2
        assert predictions_dict3
        assert_approx_objs(predictions_dict1, predictions_dict2, atol=2e-3)
        assert_approx_objs(predictions_dict1, predictions_dict3, atol=2e-3)
        logging.info("Classifications (%s): %s", request.node.name, predictions_dict1)

    # Verify that detector-only predictions match between multi-thread and multi-process
    # modes.
    @pytest.mark.slow
    def test_detect(self, request, instances_dict, model) -> None:
        predictions_dict1 = model.detect(
            instances_dict=instances_dict, run_mode="multi_thread", progress_bars=True
        )
        predictions_dict2 = model.detect(
            instances_dict=instances_dict, run_mode="multi_process", progress_bars=True
        )
        assert predictions_dict1
        assert predictions_dict2
        assert_approx_objs(predictions_dict1, predictions_dict2, atol=2e-3)
        logging.info("Detections (%s): %s", request.node.name, predictions_dict1)


# Converts a predictions dict to per-image predictions keyed by filepath.
def _predictions_by_filepath(predictions_dict: dict) -> dict[str, dict]:
    return {p["filepath"]: p for p in predictions_dict["predictions"]}


# Returns the ensembled class of each detection, or None for unclassified detections.
def _processed_classes(prediction: dict) -> list[Optional[str]]:
    return [
        (
            det["processed_classification"]["class"]
            if "processed_classification" in det
            else None
        )
        for det in prediction.get("detections", [])
    ]


class TestEndToEnd:
    """End-to-end tests checking the content of predictions."""

    # A SpeciesNet model loaded in the current process (no multiprocessing).
    @pytest.fixture(scope="class")
    def model(self, model_name: str) -> SpeciesNet:
        return SpeciesNet(model_name)

    # Full-pipeline predictions for the test instances, keyed by filepath (computed once
    # for the whole class).
    @pytest.fixture(scope="class")
    def predictions(self, model) -> dict[str, dict]:
        with open("test_data/instances_with_errors.json", encoding="utf-8") as fp:
            instances_dict = json.load(fp)
        predictions_dict = model.predict(instances_dict=instances_dict)
        assert predictions_dict
        assert predictions_dict["info"] == {"format_version": FORMAT_VERSION}
        return _predictions_by_filepath(predictions_dict)

    # Verify that output uses the current format: no legacy fields, detections sorted by
    # confidence, and classification fields only on classified detections.
    def test_output_format(self, model, predictions) -> None:
        for prediction in predictions.values():
            assert not {
                "classifications",
                "classifications_list",
                "prediction",
                "prediction_score",
                "prediction_source",
                "processed_classifications",
            } & set(prediction)
            detections = prediction.get("detections", [])

            if model.whole_image_classifier and detections:
                # The whole-image pseudo-detection comes first, and is the only
                # classified detection.
                assert detections[0]["category"] == "0"
                assert detections[0]["label"] == "whole_image_classification"
                assert detections[0]["conf"] == 1.0
                assert detections[0]["bbox"] == [0.0, 0.0, 1.0, 1.0]
                assert all(det["category"] != "0" for det in detections[1:])
                classified = [0]
            else:
                classified = [
                    idx for idx, det in enumerate(detections) if det["conf"] >= 0.1
                ]

            # Detections are sorted by decreasing confidence.
            confs = [det["conf"] for det in detections]
            assert confs == sorted(confs, reverse=True)

            if "failures" in prediction:
                continue
            for idx, det in enumerate(detections):
                if idx in classified:
                    raw = det["raw_classifications"]
                    assert (
                        len(raw["classes"])
                        == len(raw["scores"])
                        == DEFAULT_MAX_CLASSIFICATIONS_PER_DETECTION
                    )
                    assert raw["scores"] == sorted(raw["scores"], reverse=True)
                    assert set(det["processed_classification"]) == {
                        "class",
                        "score",
                        "source",
                    }
                else:
                    assert "raw_classifications" not in det
                    assert "processed_classification" not in det
                # Rollup scores are only reported by classifier-only runs.
                assert "rollup_scores" not in det

    # Verify that images with several animals/people get the right class for each
    # classified detection.
    def test_multi_object_images(self, model, predictions) -> None:
        if model.whole_image_classifier:
            pytest.skip("Whole-image models do not classify individual detections.")

        prediction = predictions["test_data/human_and_dog.jpg"]
        assert _processed_classes(prediction) == [HUMAN, DOMESTIC_DOG]
        assert [det["label"] for det in prediction["detections"]] == [
            "human",
            "animal",
        ]

        prediction = predictions["test_data/gazelles_and_zebra.jpg"]
        assert _processed_classes(prediction) == [
            THOMSONS_GAZELLE,
            THOMSONS_GAZELLE,
            PLAINS_ZEBRA,
            None,  # Below the detection threshold for classification.
            None,  # Below the detection threshold for classification.
        ]

    # Verify that when no detection reaches the classification threshold, nothing gets
    # classified.
    def test_no_classifiable_detections(self, model, predictions) -> None:
        if model.whole_image_classifier:
            pytest.skip("Whole-image models always classify the whole image.")

        # No detection at or above the threshold, so nothing gets classified.
        prediction = predictions["test_data/blank3.jpg"]
        assert prediction["detections"]
        assert _processed_classes(prediction) == [None] * len(prediction["detections"])

    # Verify that the classification options control what gets classified and reported,
    # without changing ensemble results.
    def test_classification_options(self, model) -> None:
        filepath = "test_data/gazelles_and_zebra.jpg"
        instances_dict = {"instances": [{"filepath": filepath, "country": "TZA"}]}

        # Runs the full pipeline on the test image with the given options.
        def _predict(**kwargs) -> dict:
            predictions_dict = model.predict(instances_dict=instances_dict, **kwargs)
            assert predictions_dict
            return predictions_dict["predictions"][0]

        # Counts the classified detections in a prediction.
        def _num_classified(prediction: dict) -> int:
            return sum("raw_classifications" in det for det in prediction["detections"])

        default = _predict()
        num_detections = len(default["detections"])
        if model.whole_image_classifier:
            assert _num_classified(default) == 1
            assert _num_classified(_predict(max_classifications_per_image=0)) == 1
        else:
            assert _num_classified(default) == 3
            assert (
                _num_classified(_predict(detection_threshold_for_classification=0.0))
                == num_detections
            )
            capped = _predict(max_classifications_per_image=1)
            assert _num_classified(capped) == 1
            assert "raw_classifications" in capped["detections"][0]

        # The number of reported classes doesn't affect processed classifications.
        for max_classifications in [0, 1, 2, 5, 10, None]:
            prediction = _predict(max_classifications_per_detection=max_classifications)
            det = prediction["detections"][0]
            if max_classifications is None:
                assert len(det["raw_classifications"]["classes"]) > 10
            else:
                assert len(det["raw_classifications"]["classes"]) == (
                    max_classifications
                )
            assert _processed_classes(prediction) == _processed_classes(default)

    # Verify that running the detector, classifier and ensemble separately matches
    # running the full pipeline.
    @pytest.mark.slow
    def test_classify_then_ensemble(self, model) -> None:
        with open("test_data/instances.json", encoding="utf-8") as fp:
            instances_dict = json.load(fp)

        detections_dict = model.detect(instances_dict=instances_dict)
        classifications_dict = model.classify(
            instances_dict=instances_dict,
            detections_dict=_predictions_by_filepath(detections_dict),
        )
        assert detections_dict and classifications_dict

        # Make sure classifier-only output can be written to (and read from) a file.
        classifications_dict = json.loads(json.dumps(classifications_dict))

        # Classifier-only output includes what is needed to run the ensemble later.
        for prediction in classifications_dict["predictions"]:
            for det in prediction.get("detections", []):
                if "raw_classifications" in det:
                    assert len(det["raw_classifications"]["classes"]) == (
                        DEFAULT_MAX_CLASSIFICATIONS_PER_DETECTION
                    )
                    rollup_scores = det["rollup_scores"]["scores"]
                    assert len(rollup_scores) == len(det["rollup_scores"]["classes"])
                    assert rollup_scores == sorted(rollup_scores, reverse=True)
                    assert min(rollup_scores, default=1.0) >= (
                        CLASSIFIER_ONLY_MIN_ROLLUP_SCORE
                    )
                else:
                    assert "rollup_scores" not in det

        ensemble_dict = model.ensemble_from_past_runs(
            instances_dict=instances_dict,
            classifications_dict=_predictions_by_filepath(classifications_dict),
            detections_dict=_predictions_by_filepath(detections_dict),
        )
        predictions_dict = model.predict(instances_dict=instances_dict)
        assert_approx_objs(ensemble_dict, predictions_dict, atol=2e-3)


class TestDetectorErrorHandling:
    """Tests that detector exceptions do not deadlock the inference pipeline."""

    # Builds a SpeciesNet from mocks (no model files), with the given function as
    # detector.predict().
    def _build_mock_model(self, detector_predict_fn) -> SpeciesNet:
        model = SpeciesNet.__new__(SpeciesNet)
        model.manager = None
        model.whole_image_classifier = False

        detector = mock.MagicMock()
        detector.preprocess.side_effect = lambda img: img
        detector.predict.side_effect = detector_predict_fn
        model.detector = detector

        classifier = mock.MagicMock()
        classifier.preprocess.side_effect = lambda img, bboxes=None: [
            PreprocessedImage(np.zeros((1, 1, 3), dtype=np.uint8), 10, 10)
            for _ in (bboxes or [])
        ]

        # Fake classifier: gives every crop the same class, or reports a failure for
        # images whose preprocessing failed.
        def _batch_predict(
            filepaths, imgs_list, num_classes=None, min_rollup_score=None
        ):
            del num_classes
            # Full runs only keep the rollup scores that the ensemble can use.
            assert min_rollup_score == ROLLUP_THRESHOLD
            outputs = []
            for fp, imgs in zip(filepaths, imgs_list):
                if imgs is None:
                    outputs.append(
                        {"filepath": fp, "failures": [Failure.CLASSIFIER.name]}
                    )
                else:
                    outputs.append(
                        {
                            "filepath": fp,
                            "classifications_list": [
                                {
                                    "classes": [PLAINS_ZEBRA],
                                    "scores": [0.95],
                                    "rollup_scores": {"classes": [], "scores": []},
                                }
                                for _ in imgs
                            ],
                        }
                    )
            return outputs

        classifier.batch_predict.side_effect = _batch_predict
        model.classifier = classifier

        ensemble = SpeciesNetEnsemble.__new__(SpeciesNetEnsemble)
        ensemble.model_info = mock.MagicMock(version="test")
        ensemble.enable_geofence = False
        ensemble.taxonomy_map = {}
        ensemble.geofence_map = {}
        ensemble.prediction_combiner = combine_predictions
        model.ensemble = ensemble

        return model

    # Runs multi-thread prediction in a background thread, failing the test if it
    # doesn't finish in time.
    def _run_predict_with_timeout(
        self, model: SpeciesNet, instances_dict: dict, timeout: float = 5.0
    ) -> Optional[dict]:
        outcome: dict[str, Any] = {}

        # Runs the prediction, capturing its result or its exception.
        def _worker() -> None:
            try:
                outcome["result"] = model.predict(
                    instances_dict=instances_dict,
                    run_mode="multi_thread",
                    batch_size=2,
                    progress_bars=False,
                )
            except BaseException as exc:  # pylint: disable=broad-exception-caught
                outcome["error"] = exc

        thread = threading.Thread(target=_worker, daemon=True)
        thread.start()
        thread.join(timeout=timeout)
        assert (
            not thread.is_alive()
        ), f"Pipeline hung for >{timeout}s after detector.predict() raised"
        if "error" in outcome:
            raise outcome["error"]
        return outcome.get("result")

    # Verify that when detector.predict() raises, _run_detector still sends
    # (filepath, None) downstream, then re-raises.
    def test_run_detector_enqueues_none_on_exception(self) -> None:
        detector = mock.MagicMock()
        detector.predict.side_effect = RuntimeError("detector boom")

        input_queue: queue.Queue[Any] = queue.Queue()
        detections_queue: queue.Queue[Any] = queue.Queue()
        results_dict: dict[str, Any] = {}
        input_queue.put(("bad.jpg", None))

        with pytest.raises(RuntimeError, match="detector boom"):
            _run_detector(detector, input_queue, results_dict, detections_queue)

        assert detections_queue.get_nowait() == ("bad.jpg", None)
        assert not results_dict

    # Verify that without a downstream queue (detector-only mode), _run_detector
    # re-raises and stores no result.
    def test_run_detector_without_detections_queue_propagates_exception(self) -> None:
        detector = mock.MagicMock()
        detector.predict.side_effect = RuntimeError("detector boom")

        input_queue: queue.Queue[Any] = queue.Queue()
        results_dict: dict[str, Any] = {}
        input_queue.put(("bad.jpg", None))

        with pytest.raises(RuntimeError, match="detector boom"):
            _run_detector(detector, input_queue, results_dict)

        assert not results_dict

    # Verify that the pipeline finishes, rather than hanging, when the detector fails on
    # the only image.
    def test_predict_thread_pool_does_not_hang_when_only_image_fails(
        self, monkeypatch
    ) -> None:
        monkeypatch.setattr(
            "speciesnet.multiprocessing.load_rgb_image",
            lambda _fp: PreprocessedImage(np.zeros((1, 1, 3), dtype=np.uint8), 10, 10),
        )

        # Fake detector that always fails.
        def _failing_predict(filepath: str, img: Any) -> dict:
            del img
            raise RuntimeError(f"boom on {filepath}")

        model = self._build_mock_model(_failing_predict)
        predictions_dict = self._run_predict_with_timeout(
            model,
            {"instances": [{"filepath": "bad.jpg"}]},
        )

        assert predictions_dict is not None
        assert predictions_dict["predictions"] == [
            {
                "filepath": "bad.jpg",
                "failures": [Failure.CLASSIFIER.name, Failure.DETECTOR.name],
                "model_version": "test",
            }
        ]

    # Verify that when the detector fails on one image, the pipeline finishes and the
    # other images get full predictions.
    def test_predict_thread_pool_completes_other_images_when_one_fails(
        self, monkeypatch
    ) -> None:
        monkeypatch.setattr(
            "speciesnet.multiprocessing.load_rgb_image",
            lambda _fp: PreprocessedImage(np.zeros((1, 1, 3), dtype=np.uint8), 10, 10),
        )

        # Fake detector that fails on one particular image, and returns a single animal
        # detection for the others.
        def _flaky_predict(filepath: str, img: Any) -> dict:
            del img
            if filepath == "bad.jpg":
                raise RuntimeError("boom on bad.jpg")
            return {
                "filepath": filepath,
                "detections": [
                    {
                        "category": "1",
                        "label": "animal",
                        "conf": 0.9,
                        "bbox": [0.1, 0.1, 0.5, 0.5],
                    }
                ],
            }

        model = self._build_mock_model(_flaky_predict)
        predictions_dict = self._run_predict_with_timeout(
            model,
            {
                "instances": [
                    {"filepath": "good_1.jpg"},
                    {"filepath": "bad.jpg"},
                    {"filepath": "good_2.jpg"},
                ]
            },
        )

        assert predictions_dict is not None
        predictions = predictions_dict["predictions"]
        assert [p["filepath"] for p in predictions] == [
            "good_1.jpg",
            "bad.jpg",
            "good_2.jpg",
        ]

        assert predictions[1] == {
            "filepath": "bad.jpg",
            "failures": [Failure.CLASSIFIER.name, Failure.DETECTOR.name],
            "model_version": "test",
        }

        for good_pred in (predictions[0], predictions[2]):
            assert "failures" not in good_pred
            assert len(good_pred["detections"]) == 1
            assert good_pred["detections"][0]["processed_classification"] == {
                "class": PLAINS_ZEBRA,
                "score": 0.95,
                "source": "classifier",
            }


class TestNumWorkers:
    """Tests for the number of workers used for preprocessing and geolocation."""

    # Runs a SpeciesNet method on zero images with fake pools and no model files, and
    # returns the sizes of the pools it creates, in order. The first pool is the one for
    # preprocessing and geolocation, the others are for inference.
    def _pool_sizes(self, monkeypatch, method: str, run_mode: str, **kwargs) -> list:
        thread_pool_fn = mock.MagicMock()
        process_pool_fn = mock.MagicMock()
        monkeypatch.setattr("speciesnet.multiprocessing.ThreadPool", thread_pool_fn)
        monkeypatch.setattr("speciesnet.multiprocessing.mp.Pool", process_pool_fn)

        model = SpeciesNet.__new__(SpeciesNet)
        model.manager = mock.MagicMock()
        model.manager.list.side_effect = list
        model.manager.dict.side_effect = dict
        model.whole_image_classifier = False
        model.classifier = mock.MagicMock()
        model.detector = mock.MagicMock()
        model.ensemble = mock.MagicMock()
        model.ensemble.combine.return_value = []
        getattr(model, method)(
            instances_dict={"instances": []}, run_mode=run_mode, **kwargs
        )

        used, unused = thread_pool_fn, process_pool_fn
        if run_mode == "multi_process":
            used, unused = unused, used
        unused.assert_not_called()
        return [call.args[0] for call in used.call_args_list]

    # Sets the number of logical CPUs, for all Python versions.
    def _set_cpu_count(self, monkeypatch, cpu_count: Optional[int]) -> None:
        for name in ["cpu_count", "process_cpu_count"]:
            monkeypatch.setattr(
                f"speciesnet.multiprocessing.os.{name}",
                lambda: cpu_count,
                raising=False,
            )

    # Verify that by default, multi-process mode uses one worker per CPU up to the
    # limit, and that inference always gets one worker per model.
    @pytest.mark.parametrize("method", ["predict", "classify", "detect"])
    @pytest.mark.parametrize(
        "cpu_count,expected",
        [
            (None, 1),
            (2, 2),
            (64, DEFAULT_MAX_MULTI_PROCESS_WORKERS),
        ],
    )
    def test_multi_process_default(
        self, monkeypatch, method, cpu_count, expected
    ) -> None:
        self._set_cpu_count(monkeypatch, cpu_count)
        num_workers, *inference = self._pool_sizes(monkeypatch, method, "multi_process")
        assert num_workers == expected
        assert inference == [1] * (2 if method == "predict" else 1)

    # Verify that by default, multi-thread mode isn't limited (`None` lets the pool use
    # one worker per CPU).
    @pytest.mark.parametrize("method", ["predict", "classify", "detect"])
    def test_multi_thread_default(self, monkeypatch, method) -> None:
        num_workers, *inference = self._pool_sizes(monkeypatch, method, "multi_thread")
        assert num_workers is None
        assert inference == [1] * (2 if method == "predict" else 1)

    # Verify that an explicit number of workers is used as is in both modes, even above
    # the default limit, without changing the number of inference workers.
    @pytest.mark.parametrize("method", ["predict", "classify", "detect"])
    @pytest.mark.parametrize("run_mode", ["multi_thread", "multi_process"])
    @pytest.mark.parametrize("requested", [1, DEFAULT_MAX_MULTI_PROCESS_WORKERS + 3])
    def test_explicit(self, monkeypatch, method, run_mode, requested) -> None:
        num_workers, *inference = self._pool_sizes(
            monkeypatch, method, run_mode, num_workers=requested
        )
        assert num_workers == requested
        assert inference == [1] * (2 if method == "predict" else 1)

    # Verify that invalid numbers of workers are rejected.
    @pytest.mark.parametrize("method", ["predict", "classify", "detect"])
    @pytest.mark.parametrize("requested", [0, -1])
    def test_invalid(self, monkeypatch, method, requested) -> None:
        with pytest.raises(ValueError, match="num_workers"):
            self._pool_sizes(
                monkeypatch, method, "multi_process", num_workers=requested
            )
