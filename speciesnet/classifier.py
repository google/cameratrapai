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

"""Classifier functionality of SpeciesNet.

Defines the SpeciesNetClassifier class, responsible for image classification for
SpeciesNet. It handles loading of classification models, preprocessing of input images,
and generating species predictions.
"""

__all__ = [
    "SpeciesNetClassifier",
]

import time
from typing import Any, Optional

from absl import logging
from humanfriendly import format_timespan
import numpy as np
import PIL.Image
import torch
import torchvision.transforms.functional as F

from speciesnet.constants import Failure
from speciesnet.constants import mps_inference_lock
from speciesnet.constants import OUTPUT_NUM_DECIMALS
from speciesnet.rollup_utils import RollupIndex
from speciesnet.taxonomy_utils import load_taxonomy_from_file
from speciesnet.utils import BBox
from speciesnet.utils import ModelInfo
from speciesnet.utils import PreprocessedImage

# Background for the code below: SpeciesNet's PyTorch model was converted from an ONNX
# model by the onnx2torch library.  onnx2torch turns each operation in the ONNX graph
# (e.g. "Reshape" or "Squeeze") into a small torch.nn.Module (e.g. OnnxReshape or
# OnnxSqueezeDynamicAxes), and stores constant inputs to those operations (e.g. the
# target shape of a reshape) as buffers on the model.  A "buffer" is a tensor that's
# part of a module's state (it moves with model.to(device)) but isn't a trainable
# parameter.
#
# This dict lists the onnx2torch module types whose argument at a given position is a
# shape (OnnxReshape: the target shape) or a list of axes (OnnxSqueezeDynamicAxes: the
# axes to remove), which the module converts to Python values (e.g. with
# torch.Size(shape)) every time it runs.  Keys are class names; values are the
# position of that argument in the module's forward() call (position 0 is the input
# tensor being reshaped/squeezed, position 1 is the shape/axes).
_SHAPE_ARGUMENT_POSITIONS = {
    "OnnxReshape": 1,
    "OnnxSqueezeDynamicAxes": 1,
}


def _move_shape_constants_to_cpu(model: torch.nn.Module):
    """Moves integer constants that are only used as shapes or axes to the CPU.

    Models converted from ONNX with onnx2torch store the shape argument of each
    Reshape node, and the axes argument of each Squeeze node, as an integer buffer.
    These modules convert their shape/axes argument to Python values, so when those
    buffers live on a GPU, every forward pass waits for the GPU to catch up (once per
    buffer) before it can continue queueing work. Keeping them on the CPU avoids those
    waits without changing the results. This results in a speedup of 10%-30%.

    Only integer buffers whose only use is the shape/axes argument of one of these
    modules are moved; everything else stays on the model's device. Does nothing for
    models that aren't torch.fx graphs.

    Args:
        model:
            The loaded classifier model.
    """

    # onnx2torch produces a torch.fx.GraphModule: a module whose forward() is described
    # by an explicit graph of operations ("nodes"), stored in model.graph.  We use that
    # graph to find out where each constant is used.  If the model isn't a GraphModule
    # (e.g. a future model that wasn't converted from ONNX), there's no graph, and we
    # leave the model alone.
    graph = getattr(model, "graph", None)
    if graph is None:
        return 0

    # Each node is one step of forward(), in execution order.  Every node has an "op"
    # (what kind of step it is) and a "target" (what it refers to).  The kinds we care
    # about here are:
    #
    # - "get_attr": fetch a tensor stored on the model (here, one of the constant
    #   buffers); node.target is the attribute's dotted name, e.g.
    #   "onnx_initializer_2" or "some_submodule.some_buffer"
    #
    # - "call_module": run a submodule (e.g. an OnnxReshape); node.target is the
    #   submodule's dotted name, and node.args/node.kwargs are the nodes whose
    #   outputs are passed to it
    #
    # node.users is the set of nodes that take this node's output as an input,
    # i.e. the places where this value is used.
    for node in graph.nodes:

        # We only care about nodes that fetch a stored tensor, and only if that tensor
        # is actually used somewhere (a constant with no users doesn't cost anything).
        if (node.op != "get_attr") or (len(node.users) == 0):
            continue

        # Split the dotted name into the submodule that owns the tensor and the
        # tensor's name on that submodule, e.g. "a.b.c" -> ("a.b", "c"), or
        # "onnx_initializer_2" -> ("", "onnx_initializer_2") for a tensor stored
        # directly on the top-level model.
        module_name, _, attr_name = node.target.rpartition(".")

        # Look up the submodule that owns the tensor (the model itself if the name has
        # no dots).  If it can't be found, this isn't something we understand, so we
        # skip it.
        try:
            owner = model.get_submodule(module_name) if module_name else model
        except AttributeError:
            continue

        # Look the name up among the owner's buffers.  This returns None if the
        # attribute isn't a buffer (e.g. if it's a trainable parameter), in which case
        # we leave it alone.
        tensor = owner._buffers.get(attr_name)  # pylint: disable=protected-access

        # Shapes and axes are always integer tensors; we never move anything else
        # (e.g. float constants used in arithmetic, which need to stay on the GPU).
        if (tensor is None) or (tensor.dtype not in (torch.int32, torch.int64)):
            continue

        # Nothing to do if this tensor is already on the CPU (e.g. if the model was
        # loaded on the CPU in the first place).
        if tensor.device.type == "cpu":
            continue

        # Now check every place this tensor is used.  We only move it if *every* use
        # is the shape/axes argument of a module listed in _SHAPE_ARGUMENT_POSITIONS;
        # if it's used anywhere else (e.g. as an input to GPU math), moving it to the
        # CPU could cause a device mismatch, so we leave it where it is.
        only_shape_uses = True
        for user in node.users:

            # The use has to be a call to a submodule (like OnnxReshape), as opposed to,
            # e.g., a plain torch function or a tensor method applied to this tensor.
            if user.op != "call_module":
                only_shape_uses = False
                break

            # Find the submodule being called, and look up (by class name) the position
            # of its shape/axes argument.  position is None if this module type isn't
            # one we know about.
            user_module = model.get_submodule(user.target)
            position = _SHAPE_ARGUMENT_POSITIONS.get(type(user_module).__name__)

            # This use is only safe if all of these hold:
            #
            # - the module type is one we know about (position is not None)
            # - the call actually has an argument at that position
            # - the argument at that position is this tensor
            # - this tensor isn't *also* passed as an earlier argument (e.g. as the
            #   input being reshaped, which needs to stay on the GPU)
            # - this tensor isn't also passed as a keyword argument
            if (
                (position is None)
                or (len(user.args) <= position)
                or (user.args[position] is not node)
                or (node in user.args[:position])
                or (node in user.kwargs.values())
            ):
                only_shape_uses = False
                break

        # Every use of this tensor is a shape/axes argument: replace the GPU copy of
        # the buffer with a CPU copy, under the same name in the owner's table of
        # buffers.  The get_attr node looks the tensor up by that name each time
        # forward() runs, so from now on it gets the CPU copy.
        if only_shape_uses:
            owner._buffers[attr_name] = tensor.cpu()  # pylint: disable=protected-access


class SpeciesNetClassifier:
    """Classifier component of SpeciesNet."""

    IMG_SIZE = 480
    MAX_CROP_RATIO = 0.3
    MAX_CROP_SIZE = 400

    def __init__(
        self,
        model_name: str,
        target_species_txt: Optional[str] = None,
        device: Optional[str] = None,
        force_model_download: bool = False,
    ) -> None:
        """Loads the classifier resources.

        Args:
            model_name:
                String value identifying the model to be loaded. It can be a Kaggle
                identifier (starting with `kaggle:`), a HuggingFace identifier (starting
                with `hf:`) or a local folder to load the model from.
            device:
                Specific device identifier, e.g. "cpu" or "cuda".  If None, "cuda"
                and "mps" will be used if available.
            force_model_download:
                Whether to download model files even if they are already present
                locally. Typically used to replace model files that were only partially
                downloaded, and are therefore corrupted. Has no effect when `model_name`
                refers to a local folder.
        """

        start_time = time.time()

        self.model_info = ModelInfo(
            model_name, force_model_download=force_model_download
        )

        # Select the best device available.
        if device is not None:
            logging.info("Using caller-supplied device %s.", device)
            self.device = device
        else:
            if torch.cuda.is_available():
                self.device = "cuda"
            elif torch.backends.mps.is_available():
                self.device = "mps"
            else:
                self.device = "cpu"

        # Load the model.
        logging.info("Loading model from %s.", self.model_info.classifier)
        self.model = torch.load(
            self.model_info.classifier, map_location=self.device, weights_only=False
        )

        # Set the model in inference mode.
        self.model.eval()
        for param in self.model.parameters():
            param.requires_grad = False

        # Keep shape constants on the CPU, so inference doesn't wait on the device.
        _move_shape_constants_to_cpu(self.model)

        # Load the labels.
        with open(self.model_info.classifier_labels, mode="r", encoding="utf-8") as fp:
            self.labels = {idx: line.strip() for idx, line in enumerate(fp.readlines())}

        # Used to compute the total score of each genus, family, order, etc.
        self.rollup_index = RollupIndex(
            list(self.labels.values()),
            load_taxonomy_from_file(self.model_info.taxonomy),
        )

        # Load optional target labels.
        if target_species_txt is not None:
            with open(target_species_txt, mode="r", encoding="utf-8") as fp:
                self.target_labels = [
                    line.strip()
                    for line in fp.readlines()
                    if line.strip() in self.labels.values()
                ]
            labels_to_idx = {label: idx for idx, label in self.labels.items()}
            self.target_idx = [labels_to_idx[label] for label in self.target_labels]

        end_time = time.time()
        logging.info(
            "Loaded SpeciesNetClassifier in %s on %s.",
            format_timespan(end_time - start_time),
            self.device.upper(),
        )

    def preprocess(
        self,
        img: Optional[PIL.Image.Image],
        bboxes: Optional[list[BBox]] = None,
        resize: bool = True,
    ) -> Optional[list[PreprocessedImage]]:
        """Preprocesses an image according to this classifier's needs.

        This method prepares an input image for classification. It handles
        image loading, cropping, and resizing to the expected
        input size for the classifier model.

        In `always_crop` mode images are cropped according to the bounding boxes
        provided, producing one crop per bounding box (and no crops at all if no
        bounding boxes are provided). In `full_image` mode, bounding boxes are ignored,
        and the top and bottom of the image are cropped to prevent learning
        correlations between camera brand and species priors, producing a single crop.
        See the paper for more details.

        Args:
            img:
                PIL image to preprocess. If `None`, no preprocessing is performed.
            bboxes:
                Optional list of bounding boxes. Needed for some types of classifiers to
                crop the image to specific bounding boxes during preprocessing.
            resize:
                Whether to resize the image to some expected dimensions.

        Returns:
            A list of preprocessed images (one element per bounding box in `always_crop`
            mode, a single element in `full_image` mode), or `None` if no image was
            provided.
        """
        if img is None:
            return None

        img_tensor = F.pil_to_tensor(img)  # HWC to CHW.
        img_tensor = F.convert_image_dtype(img_tensor, torch.float32)

        results = []
        if self.model_info.type_ == "always_crop":
            for bbox in bboxes or []:
                # Round box coordinates to the precision used when writing predictions
                # to file, so that crops are identical whether boxes come directly from
                # the detector or are read back from a predictions file.
                bbox = BBox(
                    *(
                        round(float(v), OUTPUT_NUM_DECIMALS)
                        for v in (bbox.xmin, bbox.ymin, bbox.width, bbox.height)
                    )
                )
                crop = F.crop(
                    img_tensor,
                    int(bbox.ymin * img.height),
                    int(bbox.xmin * img.width),
                    int(bbox.height * img.height),
                    int(bbox.width * img.width),
                )
                if resize:
                    crop = F.resize(
                        crop,
                        [
                            SpeciesNetClassifier.IMG_SIZE,
                            SpeciesNetClassifier.IMG_SIZE,
                        ],
                        antialias=False,
                    )
                crop = F.convert_image_dtype(crop, torch.uint8)
                crop = crop.permute([1, 2, 0])  # CHW to HWC.
                results.append(PreprocessedImage(crop.numpy(), img.width, img.height))

        elif self.model_info.type_ == "full_image":
            # Crop top and bottom of image.
            target_height = max(
                int(img.height * (1.0 - SpeciesNetClassifier.MAX_CROP_RATIO)),
                img.height - SpeciesNetClassifier.MAX_CROP_SIZE,
            )
            crop = F.center_crop(img_tensor, [target_height, img.width])

            if resize:
                crop = F.resize(
                    crop,
                    [SpeciesNetClassifier.IMG_SIZE, SpeciesNetClassifier.IMG_SIZE],
                    antialias=False,
                )

            crop = F.convert_image_dtype(crop, torch.uint8)
            crop = crop.permute([1, 2, 0])  # CHW to HWC.
            results.append(PreprocessedImage(crop.numpy(), img.width, img.height))

        return results

    def predict(
        self,
        filepath: str,
        imgs: Optional[list[PreprocessedImage]],
        num_classes: Optional[int] = 5,
        min_rollup_score: Optional[float] = None,
    ) -> dict[str, Any]:
        """Runs inference on the preprocessed crops of a given image.

        Args:
            filepath:
                Location of image to run inference on. Used for reporting purposes only,
                and not for loading the image.
            imgs:
                List of preprocessed image crops to run inference on. If `None`, a
                failure message is reported back. If empty, there is nothing to
                classify and an empty list of classifications is reported back.
            num_classes:
                Number of top classes to report for each crop. If `None`, all classes
                are reported.
            min_rollup_score:
                Controls how rollup scores are reported. See `batch_predict()` for
                details.

        Returns:
            A dict containing either the top classifications for each of the given
            image crops (in decreasing order of confidence scores), or a failure message
            if no preprocessed image was provided.
        """

        return self.batch_predict(
            [filepath],
            [imgs],
            num_classes=num_classes,
            min_rollup_score=min_rollup_score,
        )[0]

    def batch_predict(
        self,
        filepaths: list[str],
        imgs_list: list[Optional[list[PreprocessedImage]]],
        num_classes: Optional[int] = 5,
        min_rollup_score: Optional[float] = None,
    ) -> list[dict[str, Any]]:
        """Runs inference on a batch of preprocessed images.

        Args:
            filepaths:
                List of image locations to run inference on. Used for reporting purposes
                only, and not for loading the images.
            imgs_list:
                List of lists of preprocessed image crops to run inference on, one list
                per image. If a list is `None`, a corresponding failure message is
                reported back. If a list is empty, an empty list of classifications is
                reported back.
            num_classes:
                Number of top classes to report for each crop. If `None`, all classes
                are reported.
            min_rollup_score:
                If `None`, the "rollup_scores" of each crop are reported as an array
                with a value for every taxon, in the order of `self.rollup_index.taxa`.
                Otherwise, they are reported in as a dict keys "classes" and "scores" (
                both lists). This only affects how rollup scores are reported: they are
                always computed from all classes.

        Returns:
            A list of dict results. Each dict result contains `classifications_list`
            with the top classifications for each corresponding crop image, in the same
            order as the crops (and in decreasing order of confidence scores for each
            crop), or a failure message if no preprocessed image was provided. Each
            classification also includes "rollup_scores", i.e. the total score of each
            taxon above the species level.
        """

        predictions = {}

        inference_filepaths = []
        batch_arr = []

        for filepath, imgs in zip(filepaths, imgs_list):
            if imgs is None:
                predictions[filepath] = {
                    "filepath": filepath,
                    "failures": [Failure.CLASSIFIER.name],
                }
                continue

            predictions[filepath] = {"filepath": filepath, "classifications_list": []}

            for img in imgs:
                inference_filepaths.append(filepath)
                batch_arr.append(img.arr / 255.0)

        if not batch_arr:
            return [predictions[fp] for fp in filepaths if fp in predictions]

        batch_arr = np.stack(batch_arr, axis=0, dtype=np.float32)

        # Process crops in chunks of at most `max_crop_batch_size` so that a batch of
        # images with many bounding boxes does not cause excessive memory allocation
        # (especially on MPS unified memory) or hold the MPS lock for too long.
        max_crop_batch_size = 8
        logits_list = []
        for idx in range(0, len(batch_arr), max_crop_batch_size):
            chunk_arr = batch_arr[idx : idx + max_crop_batch_size]
            # On MPS devices, make sure all MPS operations happen serially.  This
            # lock is a no-op on non-MPS devices.
            with mps_inference_lock(self.device):
                chunk_tensor = torch.from_numpy(chunk_arr).to(self.device)
                logits_list.append(self.model(chunk_tensor).cpu())
                del chunk_tensor
        if self.device == "mps":
            with mps_inference_lock(self.device):
                torch.mps.empty_cache()
        logits = torch.cat(logits_list, dim=0)
        scores = torch.softmax(logits, dim=-1)
        rollup_scores = self.rollup_index.compute(scores.numpy())
        num_labels = scores.shape[-1]
        k = num_labels if num_classes is None else min(num_classes, num_labels)
        scores, indices = torch.topk(scores, k=k, dim=-1)

        for crop_idx, (filepath, scores_arr, indices_arr, rollup_arr) in enumerate(
            zip(
                inference_filepaths,
                scores.numpy(),
                indices.numpy(),
                rollup_scores,
            )
        ):

            classification = {
                "classes": [self.labels[idx] for idx in indices_arr],
                "scores": scores_arr.tolist(),
                "rollup_scores": (
                    # Copy the array, so it doesn't keep the whole batch in memory.
                    rollup_arr.copy()
                    if min_rollup_score is None
                    else self.rollup_index.to_dict(rollup_arr, min_rollup_score)
                ),
            }

            if hasattr(self, "target_idx"):
                classification.update(
                    {
                        "target_classes": self.target_labels,
                        "target_logits": [
                            float(logits[crop_idx][idx]) for idx in self.target_idx
                        ],
                    }
                )

            predictions[filepath]["classifications_list"].append(classification)

        return [
            predictions[filepath] for filepath in filepaths if filepath in predictions
        ]
