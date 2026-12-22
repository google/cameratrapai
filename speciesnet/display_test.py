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

import numpy as np
import PIL.Image
import PIL.ImageColor

from speciesnet.constants import Detection
from speciesnet.display import DETECTIONS_COLOR_MAP
from speciesnet.display import draw_bboxes
from speciesnet.utils import whole_image_detection


class TestDrawBboxes:
    """Tests for drawing detection bounding boxes."""

    # Verify that drawing with no detections returns an unchanged RGBA image.
    def test_empty_detections_leaves_image_unchanged(self) -> None:
        img = PIL.Image.new("RGB", (200, 150), color=(40, 80, 120))
        result = draw_bboxes(img, [])

        assert result.mode == "RGBA"
        assert result.size == img.size
        assert np.array_equal(np.asarray(result), np.asarray(img.convert("RGBA")))

    # Verify that animal, human, and vehicle detections render in their mapped colors.
    def test_draws_standard_detections(self) -> None:
        img = PIL.Image.new("RGB", (200, 150), color=(40, 80, 120))
        detections = [
            {
                "category": "1",
                "label": Detection.ANIMAL.value,
                "conf": 1.0,
                "bbox": [0.1, 0.2, 0.2, 0.3],
            },
            {
                "category": "2",
                "label": Detection.HUMAN.value,
                "conf": 1.0,
                "bbox": [0.4, 0.2, 0.2, 0.3],
            },
            {
                "category": "3",
                "label": Detection.VEHICLE.value,
                "conf": 1.0,
                "bbox": [0.7, 0.2, 0.2, 0.3],
            },
        ]

        result = draw_bboxes(img, detections)
        result_arr = np.asarray(result)

        assert result.mode == "RGBA"
        assert result.size == img.size
        for det in detections:
            xmin, ymin, width, height = det["bbox"]
            mid_x = int((xmin + width / 2) * img.width)
            bottom_y = int((ymin + height) * img.height) - 1
            expected_rgba = (
                *PIL.ImageColor.getrgb(DETECTIONS_COLOR_MAP[det["label"]])[:3],
                255,
            )
            assert tuple(result_arr[bottom_y, mid_x]) == expected_rgba

    # Verify that a whole-image pseudo-detection is skipped rather than raising
    # KeyError.
    def test_skips_whole_image_pseudo_detection(self) -> None:
        img = PIL.Image.new("RGB", (200, 150), color=(40, 80, 120))
        result = draw_bboxes(img, [whole_image_detection()])

        assert result.mode == "RGBA"
        assert np.array_equal(np.asarray(result), np.asarray(img.convert("RGBA")))

    # Verify that a whole-image pseudo-detection alongside real detections produces the
    # same image as drawing only the real detections.
    def test_whole_image_with_real_detections_matches_real_only(self) -> None:
        img = PIL.Image.new("RGB", (200, 150), color=(40, 80, 120))
        real_detections = [
            {
                "category": "1",
                "label": Detection.ANIMAL.value,
                "conf": 0.90,
                "bbox": [0.15, 0.25, 0.4, 0.5],
            },
            {
                "category": "2",
                "label": Detection.HUMAN.value,
                "conf": 0.50,
                "bbox": [0.6, 0.3, 0.25, 0.4],
            },
        ]

        with_whole_image = draw_bboxes(img, [whole_image_detection(), *real_detections])
        real_only = draw_bboxes(img, real_detections)

        assert np.array_equal(np.asarray(with_whole_image), np.asarray(real_only))
