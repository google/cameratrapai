# Advanced topics

## Table of Contents

- [Overview](#overview)
- [Running each component of run_model separately](#running-each-component-separately)
- [Alternative installation variants of the SpeciesNet Python package](#alternative-installation-variants)
- [SpeciesNet model variants](#speciesnet-model-variants)
- [Alternative input formats for run_model](#alternative-input-formats-for-run_model)
- [Updating the geofence](#updating-the-geofence)
- [Contributing code](#contributing-code)
- [Build status](#build-status)

## Overview

This document contains information about running SpeciesNet that is only relevant to a small subset of users.

## Running each component separately

Rather than running everything at once, you may want to run the detection, classification, and ensemble steps separately.  You can do that like this:

- Run the detector:

  > ```python -m speciesnet.scripts.run_model --detector_only --folders "c:\your\image\folder" --predictions_json "c:\your_detector_output_file.json"```

- Run the classifier, passing the file that you just created, which contains detection results:

  > ```python -m speciesnet.scripts.run_model --classifier_only --folders "c:\your\image\folder" --predictions_json "c:\your_clasifier_output_file.json" --detections_json "c:\your_detector_output_file.json"```

- Run the ensemble step, passing both the files that you just created, which contain the detection and classification results:

  > ```python -m speciesnet.scripts.run_model --ensemble_only --folders "c:\your\image\folder" --predictions_json "c:\your_ensemble_output_file.json" --detections_json "c:\your_detector_output_file.json" --classifications_json "c:\your_clasifier_output_file.json" --country CAN```

Note that in this example, we have specified the country code only for the ensemble step; the geofencing is part of the ensemble component, so the country code is only relevant for this step.

## Alternative installation variants

Depending on how you plan to run SpeciesNet, you may want to install additional dependencies:

- Minimal requirements:

  `pip install speciesnet`

- Minimal + notebook requirements:

  `pip install speciesnet[notebooks]`

- Minimal + server requirements:

  `pip install speciesnet[server]`

- Minimal + cloud requirements (`az` / `gs` / `s3`), e.g.:

  `pip install speciesnet[gs]`

- Any combination of the above requirements, e.g.:

  `pip install speciesnet[notebooks,server]`

## SpeciesNet model variants

There are two variants of the SpeciesNet classifier, which lend themselves to different ensemble strategies:

- [v4.0.3a](model_cards/v4.0.1a.md) (default): Always-crop model, i.e. we run the detector first, then run the classifier on the pixels within each detection above a confidence threshold.
- [v4.0.3b](model_cards/v4.0.1b.md): Full-image model, i.e. we run both the detector and the species classifier on the full image, independently.

Both links point to the model cards for the 4.0.1 models; model cards were not updated for the 4.0.3 release, which only included changes to geofencing rules and minor taxonomy updates.

run_model.py defaults to v4.0.3a, but you can specify one model or the other using the --model option, for example:

- `--model kaggle:google/speciesnet/pyTorch/v4.0.3a/1`
- `--model kaggle:google/speciesnet/pyTorch/v4.0.3b/1`

If you are a DIY type and you plan to run the models outside of our ensemble, a couple of notes:

- The crop classifier (v4.0.3a) expects images to be cropped tightly to animals, then resized to 480x480px.
- The whole-image classifier (v4.0.3b) expects images to have been cropped vertically to remove some pixels from the top and bottom, then resized to 480x480px.

See [classifier.py](https://github.com/google/cameratrapai/blob/master/speciesnet/classifier.py) to see how preprocessing is implemented for both classifiers.

## Alternative input formats for run_model

In the examples in the [main README](README.md), we demonstrate calling `run_model.py` using the `--folders` option to point to your images, and optionally using the `--country` options to tell the ensemble what country your images came from.  `run_model.py` can also load a list of images from a .json file in the following format; this is particularly useful if you want to specify different countries/states for different subsets of your images.

When you call the model, you can either prepare your requests to match this format or, in some cases, other supported formats will be converted to this automatically.

```text
{
    "instances": [
        {
            "filepath": str  => Image filepath
            "country": str (optional)  => 3-letter country code (ISO 3166-1 Alpha-3) for the location where the image was taken
            "admin1_region": str (optional)  => First-level administrative division (in ISO 3166-2 format) within the country above
            "latitude": float (optional)  => Latitude where the image was taken
            "longitude": float (optional)  => Longitude where the image was taken
        },
        ...  => A request can contain multiple instances in the format above.
    ]
}
```

admin1_region is currently only supported in the US, where valid values for admin1_region are two-letter state codes.

Latitude and longitude are only used to determine admin1_region, so if you are specifying a state code, you don't need to specify latitude and longitude.

## Updating the geofence

Each SpeciesNet model version has a hand-edited source geofence in the `data` folder (`data/geofence_4.0.json` and `data/geofence_4.1.json`). The format of these files is described at the top of `speciesnet/scripts/generate_geofence_release.py`. The files that ship with each model version live in `data/model_package/[version]`:

- the model's labels file, which lists the categories the model can predict
- the release taxonomy file (`taxonomy_release_[version].txt`), which lists those categories and all of their parent taxa; this is generated from the labels file
- the release geofence (`geofence_release_[version].json`), which is generated from the source geofence and the labels file

To regenerate these files, run the following commands from the root of the SpeciesNet repo. The first time you build a taxonomy file, the Wildlife Insights taxonomy is downloaded and cached in your system's temp folder.

The `--compare_to` option prints a warning for any species that has a different range in the other version's source geofence. Species should have the same range in every version unless there's a reason for them not to.

### SpeciesNet 4.0

```bash
python -m speciesnet.scripts.build_release_taxonomy \
    --labels_file data/model_package/4.0/always_crop_99710272_22x8_v12_epoch_00148.labels.txt \
    --output data/model_package/4.0/taxonomy_release_4.0.txt

python -m speciesnet.scripts.generate_geofence_release \
    --source data/geofence_4.0.json \
    --labels_file data/model_package/4.0/always_crop_99710272_22x8_v12_epoch_00148.labels.txt \
    --output data/model_package/4.0/geofence_release_4.0.json \
    --compare_to data/geofence_4.1.json
```

### SpeciesNet 4.1

```bash
python -m speciesnet.scripts.build_release_taxonomy \
    --labels_file data/model_package/4.1/labels_4.1.0_20261201_normalized.txt \
    --output data/model_package/4.1/taxonomy_release_4.1.txt

python -m speciesnet.scripts.generate_geofence_release \
    --source data/geofence_4.1.json \
    --labels_file data/model_package/4.1/labels_4.1.0_20261201_normalized.txt \
    --output data/model_package/4.1/geofence_release_4.1.json \
    --compare_to data/geofence_4.0.json
```

After building the 4.1 taxonomy file, regenerate the mapping from 4.0 categories to 4.1 categories (`data/model_package/4.1/speciesnet_4.0_to_4.1_mapping.txt`):

```bash
python -m speciesnet.scripts.make_4_0_to_4_1_mapping
```

## Converting .keras to .pt

SpeciesNet models are trained in TensorFlow and converted to PyTorch .pt files before release.  Conversion looks like this:

```bash
mamba create -n speciesnet-convert python=3.12 pip -y && mamba activate speciesnet-convert
pip install tf2onnx onnx2torch tensorflow tf_keras
TF_USE_LEGACY_KERAS=1 python -m tf2onnx.convert --keras "model.keras" --output "model.onnx"
python -c 'from onnx2torch import convert; import torch; model = convert("model.onnx"); torch.save(model, "model.pt")'
```

## Contributing code

If you're interested in contributing to our repo, rather than installing via pip, we recommend cloning the repo, creating a Python virtual environment for development, and installing the package locally using the following command:

```bash
pip install -e .[dev]
```

We use the following tools for testing and validating code:

- [`pytest`](https://github.com/pytest-dev/pytest/) for running tests:

    ```bash
    pytest -vv
    ```

    To run a shorter version of the test suite, which skips the slowest tests:

    ```bash
    pytest -vv --quick
    ```

- [`black`](https://github.com/psf/black) for formatting code:

    ```bash
    black .
    ```

- [`isort`](https://github.com/PyCQA/isort) for sorting Python imports consistently:

    ```bash
    isort .
    ```

- [`pylint`](https://github.com/pylint-dev/pylint) for linting Python code and flag various issues:

    ```bash
    pylint . --recursive=yes
    ```

- [`pyright`](https://github.com/microsoft/pyright) for static type checking:

    ```bash
    pyright
    ```

- [`pymarkdown`](https://github.com/jackdewinter/pymarkdown) for linting Markdown files:

    ```bash
    pymarkdown scan **/*.md
    ```

Handy one-liner to run all of the code formatting/checking steps from above:

```bash
black . && isort . && pylint . --recursive=yes && pyright
```

If you submit a PR to contribute your code back to this repo, you will be asked to sign a contributor license agreement; see [CONTRIBUTING.md](CONTRIBUTING.md) for more information.

## Build status

[![Python tests](https://github.com/google/cameratrapai/actions/workflows/python_tests.yml/badge.svg)](https://github.com/google/cameratrapai/actions/workflows/python_tests.yml)
[![Python style checks](https://github.com/google/cameratrapai/actions/workflows/python_style_checks.yml/badge.svg)](https://github.com/google/cameratrapai/actions/workflows/python_style_checks.yml)
[![Markdown style checks](https://github.com/google/cameratrapai/actions/workflows/markdown_style_checks.yml/badge.svg)](https://github.com/google/cameratrapai/actions/workflows/markdown_style_checks.yml)
