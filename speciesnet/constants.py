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

"""Useful constants."""

__all__ = [
    "CLASSIFIER_ONLY_MIN_ROLLUP_SCORE",
    "Classification",
    "DEFAULT_DETECTION_THRESHOLD_FOR_CLASSIFICATION",
    "DEFAULT_MAX_CLASSIFICATIONS_PER_DETECTION",
    "DEFAULT_MAX_MULTI_PROCESS_WORKERS",
    "Detection",
    "FORMAT_VERSION",
    "OUTPUT_NUM_DECIMALS",
    "ROLLUP_THRESHOLD",
    "mps_inference_lock",
]

import contextlib
import enum
import threading
from typing import Iterator, Optional

# Version of the output format written by SpeciesNet, reported in the "info" section of
# output files.
FORMAT_VERSION = "20261015"

# Detections with a confidence score at or above this threshold are run through the
# classifier (unless the maximum number of classifications per image is reached).
DEFAULT_DETECTION_THRESHOLD_FOR_CLASSIFICATION = 0.1

# Number of top classes to report in the raw classifications of each detection. This has
# no impact on processed classifications: the ensemble only uses the top class, along
# with rollup scores that are computed from all classes.
DEFAULT_MAX_CLASSIFICATIONS_PER_DETECTION = 2

# Default limit on the number of worker processes used for image loading/preprocessing
# and geolocation in multi-process mode.  This has nothing to do with inference: the
# detector and the classifier always have one worker each.
DEFAULT_MAX_MULTI_PROCESS_WORKERS = 4

# When the top class isn't confident enough, the ensemble rolls predictions up to the
# first taxonomic level (genus, family, order, class, kingdom) where a taxon has a total
# score above this threshold.
#
# To save memory, runs that include both the classifier and the ensemble only keep
# rollup scores of at least this value. That has no impact on predictions, because lower
# rollup scores are never used: geofencing also uses rollup scores, but only for animals
# whose top class has a score above this value (see `combine_predictions()`), and it
# only rolls up to taxa that score at least as high as the top class.
ROLLUP_THRESHOLD = 0.65

# Smallest rollup score written to the output of classifier-only runs.
#
# This only matters for classifier-only runs (e.g. run_model --classifier_only).
# Classifier-only output includes a "rollup_scores" field, with the total score of each
# genus, family, order, class, etc., so that the ensemble can be run later, as a
# separate step. This constant just keeps those files small, by leaving out negligible
# totals.
#
# Even for classifier-only runs, this value has no impact on predictions, as long as
# it's lower than ROLLUP_THRESHOLD: scores are added up over all classes *before* small
# totals are left out, and rollup only ever uses totals above ROLLUP_THRESHOLD.
CLASSIFIER_ONLY_MIN_ROLLUP_SCORE = 0.01

# Number of decimal places to which floating-point values (e.g. scores and bounding
# box coordinates) are rounded when predictions are written to file. Bounding box
# coordinates are also rounded to this precision before cropping, so that classifying
# detections read back from a predictions file produces the same crops as classifying
# detections directly from the detector.
OUTPUT_NUM_DECIMALS = 5


class Classification(str, enum.Enum):
    """Enum of common classification values.

    The classifier is not limited to these and can predict other string values as well.
    This enum only contains values with a special meaning during the inference process.
    """

    # pylint: disable=line-too-long
    BLANK = "f1856211-cfb7-4a5b-9158-c0f72fd09ee6;;;;;;blank"
    ANIMAL = "1f689929-883d-4dae-958c-3d57ab5b6c16;;;;;;animal"
    HUMAN = "990ae9dd-7a59-4344-afcb-1b7b21368000;mammalia;primates;hominidae;homo;sapiens;human"
    VEHICLE = "e2895ed5-780b-48f6-8a11-9e27cb594511;;;;;;vehicle"
    UNKNOWN = "f2efdae9-efb8-48fb-8a91-eccf79ab4ffb;no cv result;no cv result;no cv result;no cv result;no cv result;no cv result"


class Detection(str, enum.Enum):
    """Enum of all possible detection values."""

    WHOLE_IMAGE = "whole_image_classification"
    ANIMAL = "animal"
    HUMAN = "human"
    VEHICLE = "vehicle"

    @classmethod
    def from_category(cls, category: str) -> Optional["Detection"]:
        """Transforms a numeric category from the detector into an enum value.

        Args:
            category: Numeric category from the detector, provided as a string (e.g.
            "0", "1", "2", "3"). Category "0" never comes from the detector itself; it
            represents the single whole-image pseudo-detection used by whole-image
            classifiers.

        Returns:
            Enum detection value corresponding to the given numeric category. If
            category is not one of "0", "1", "2" or "3", returns `None`.
        """

        category_to_label = {
            "0": Detection.WHOLE_IMAGE,
            "1": Detection.ANIMAL,
            "2": Detection.HUMAN,
            "3": Detection.VEHICLE,
        }
        return category_to_label.get(category)


class Failure(enum.Flag):
    """Enum of flags used to indicate which model components failed during inference."""

    CLASSIFIER = enum.auto()
    DETECTOR = enum.auto()
    GEOLOCATION = enum.auto()


# PyTorch's MPS backend shares a single Metal command buffer per process, and a
# Metal command buffer cannot be encoded from more than one thread at a time.
# The inference pipeline runs the detector and the classifier concurrently, and
# both models live in the same process whether or not multiprocessing is enabled,
# since with multiprocessing they are both hosted by the same SyncManager server.
#
# This lock guards both inference calls with a process-wide lock (only on MPS).
_MPS_INFERENCE_LOCK = threading.Lock()


@contextlib.contextmanager
def mps_inference_lock(device: str) -> Iterator[None]:
    """Serializes model inference when running on MPS.

    Callers must hold this across the whole inference call, including moving inputs
    onto the device and moving results back off it. MPS work is asynchronous, so
    releasing the lock before the results have been transferred would leave work
    queued on the shared command buffer and defeat the purpose.

    Args:
        device:
            Device inference is about to run on, e.g. "cpu", "cuda" or "mps".

    Yields:
        Nothing. On devices other than MPS this is a no-op and acquires no lock.
    """

    if device != "mps":
        yield
        return
    with _MPS_INFERENCE_LOCK:
        yield
