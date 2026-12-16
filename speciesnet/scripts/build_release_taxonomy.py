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

"""Builds the release taxonomy file for a SpeciesNet model.

The release taxonomy file (e.g. taxonomy_release_4.1.txt) lists every taxon the
ensemble might produce: every category in the model's labels file, plus all of
their parent taxa, plus a few non-taxonomic categories ("blank", "vehicle",
"animal", and "no cv result").  Each line is a seven-token string:

    [GUID];[class];[order];[family];[genus];[species];[common name]

GUIDs and common names for parent taxa come from the public Wildlife Insights
taxonomy, which is downloaded once and cached in the system temp folder.  Parent
taxa that aren't in the Wildlife Insights taxonomy get a GUID derived from their
taxon string, so building the same labels file twice gives the same output.

Lines in the labels file that share a five-token taxon string (e.g. two model
outputs for the same species, with different GUIDs) must have the same common
name; only the first of those lines goes into the taxonomy file.

The release geofence is built separately; see generate_geofence_release.py.

Example (from the root of the SpeciesNet repo):

python -m speciesnet.scripts.build_release_taxonomy \
    --labels_file data/model_package/4.1/labels_4.1.0_20261201_normalized.txt \
    --output data/model_package/4.1/taxonomy_release_4.1.txt
"""

from collections import defaultdict
import json
import os
from pathlib import Path
import tempfile
from typing import Optional, Union
import uuid

from absl import app
from absl import flags
import requests
from tqdm import tqdm

_LABELS_FILE = flags.DEFINE_string(
    "labels_file",
    None,
    "Path to the model's labels file (.txt)",
    required=True,
)
_OUTPUT = flags.DEFINE_string(
    "output",
    None,
    "Output path for the release taxonomy file (.txt)",
    required=True,
)

# Handy type alias.
StrPath = Union[str, Path]

# Constants used for downloading the Wildlife Insights taxonomy when we need to generate
# taxonomy_release.txt (which requires GUIDs for parent taxa of the taxa that appear
# in the labels file).
wildlife_insights_page_size = 30000
wildlife_insights_taxonomy_url = (
    "https://api.wildlifeinsights.org/api/v1/taxonomy/taxonomies-all?"
    "fields=class,order,family,genus,species,authority,taxonomyType,uniqueIdentifier,"
    f"commonNameEnglish&page[size]={wildlife_insights_page_size}"
)

# These are the only non-taxonomic strings we expect to see in the labels file and/or
# the taxonomy file.
vehicle_string = "e2895ed5-780b-48f6-8a11-9e27cb594511;;;;;;vehicle"
blank_string = "f1856211-cfb7-4a5b-9158-c0f72fd09ee6;;;;;;blank"
animal_string = "1f689929-883d-4dae-958c-3d57ab5b6c16;;;;;;animal"
no_cv_result_string = "f2efdae9-efb8-48fb-8a91-eccf79ab4ffb;no cv result;no cv result;no cv result;no cv result;no cv result;no cv result"

# It's not ideal to hard-code these here, but because we have this check in place now, this
# list is not expected to grow.  Also see:
#
# https://github.com/google/cameratrapai/issues/52
#
# Lines in the labels file that share a five-token taxon string must also share a common
# name (see _validate_label_lines).  Only the first such line in the labels file goes
# into the taxonomy file, so its GUID is the one used when predictions are rolled up to
# that taxon.
known_duplicate_five_token_strings = set()
known_duplicate_five_token_strings.add(
    "aves;passeriformes;muscicapidae;copsychus;malabaricus"
)
known_duplicate_five_token_strings.add("mammalia;artiodactyla;;;")
known_duplicate_five_token_strings.add("aves;pelecaniformes;ardeidae;ardea;alba")
known_duplicate_five_token_strings.add("mammalia;carnivora;mustelidae;;")
known_duplicate_five_token_strings.add("mammalia;rodentia;cricetidae;;")

# Added for SpeciesNet 4.1: the model has two outputs for the red brocket (Mazama
# americana), with different GUIDs.
known_duplicate_five_token_strings.add(
    "mammalia;artiodactyla;cervidae;mazama;americana"
)

# Added for SpeciesNet 4.1: the model has separate outputs for the old
# (Phalacrocorax auritus) and new (Nannopterum auritum) names for the double-crested
# cormorant; both are mapped to the new name, with different GUIDs.
known_duplicate_five_token_strings.add(
    "aves;suliformes;phalacrocoracidae;nannopterum;auritum"
)

# Namespace for the GUIDs we make up for parent taxa that aren't in the Wildlife
# Insights taxonomy (see generate_release_taxonomy_from_label_list).  The value is
# arbitrary, but changing it would change those GUIDs.
made_up_guid_namespace = uuid.UUID("9f4c3b8e-2d61-4a57-8e0b-6c1f5a2d7e93")

# We read parent taxa of the SpeciesNet categories from the Wildlife Insights taxonomy.
# This is a live taxonomy, so we allow a few hard-coded replacements to help match
# taxonomic entities that are in transition.
taxonomic_replacements = {}
taxonomic_replacements["cetartiodactyla"] = "artiodactyla"


def _generate_parent_taxon_strings(s):
    """Given a five-token taxon string in a;b;c;d;e format,
    generates the taxon strings for all parents (e.g. a;b;c;d;;).
    """

    tokens = s.split(";")
    n_tokens = len(tokens)
    assert n_tokens == 5
    output_strings = []
    i_token = n_tokens - 1
    while i_token > 0:
        # Skip tokens that are already empty
        if len(tokens[i_token]) == 0:
            i_token -= 1
            continue
        else:
            tokens[i_token] = ""
            output_string = ";".join(tokens)
            output_strings.append(output_string)
    return output_strings


def _generic_common_name(five_token_taxon_string: str) -> str:
    """Generates a placeholder common name for a taxon that has no common name.

    By convention, genus-level taxa are named "[genus] species" (e.g. "felis
    species"), and taxa at higher levels are named "[taxon] [level]" (e.g.
    "felidae family").  Species-level taxa are named "[genus] [species]".

    Args:
        five_token_taxon_string: a five-token taxon string, e.g. "mammalia;carnivora;felidae;;"

    Returns:
        A generic common name, e.g. "felidae family".
    """

    tokens = five_token_taxon_string.split(";")
    assert len(tokens) == 5, f"Illegal taxon string {five_token_taxon_string}"
    class_name, order, family, genus, species = tokens
    if len(species) > 0:
        return f"{genus} {species}"
    if len(genus) > 0:
        return f"{genus} species"
    if len(family) > 0:
        return f"{family} family"
    if len(order) > 0:
        return f"{order} order"
    if len(class_name) > 0:
        return f"{class_name} class"
    raise ValueError(f"Cannot generate a common name for {five_token_taxon_string}")


def _join_numbers(numbers: list[int]) -> str:
    """Formats a list of line numbers for an error message, e.g. "3, 7"."""

    return ", ".join(str(n) for n in numbers)


def _validate_label_lines(lines: list[str], labels_path: StrPath) -> None:
    """Raise an error if a labels file contains malformed or duplicate lines.

    Specifically, every line must be a seven-token string with a non-empty
    common name, and no line may appear more than once.  Two model outputs may
    legitimately share a five-token taxon string (see
    known_duplicate_five_token_strings), but they should never be
    byte-identical; such outputs should have different GUIDs.  Lines that share
    a five-token taxon string must also share a common name, because the common
    name is just a readable version of the taxon string.

    Args:
        lines: the (stripped) lines of the labels file.
        labels_path: the path the lines were read from, used for error reporting.

    Raises:
        ValueError: if any line is malformed, is missing a common name,
            appears more than once, or shares a five-token taxon string with a
            line that has a different common name.
    """

    malformed_lines = []
    lines_without_common_names = []
    for i_line, line in enumerate(lines):
        tokens = line.split(";")
        if len(tokens) != 7:
            malformed_lines.append(f"line {i_line + 1}: {line}")
        elif len(tokens[6].strip()) == 0:
            lines_without_common_names.append(f"line {i_line + 1}: {line}")
    if len(malformed_lines) > 0:
        raise ValueError(
            "{} line(s) in labels file {} do not have seven tokens:\n{}".format(
                len(malformed_lines), labels_path, "\n".join(malformed_lines)
            )
        )
    if len(lines_without_common_names) > 0:
        raise ValueError(
            "{} line(s) in labels file {} are missing a common name:\n{}".format(
                len(lines_without_common_names),
                labels_path,
                "\n".join(lines_without_common_names),
            )
        )

    line_numbers = defaultdict(list)
    for i_line, line in enumerate(lines):
        line_numbers[line].append(i_line + 1)

    duplicates = {
        line: numbers for line, numbers in line_numbers.items() if len(numbers) > 1
    }
    if len(duplicates) > 0:
        details = "\n".join(
            "lines {}: {}".format(", ".join(str(n) for n in numbers), line)
            for line, numbers in duplicates.items()
        )
        raise ValueError(
            "{} line(s) appear more than once in labels file {}:\n{}".format(
                len(duplicates), labels_path, details
            )
        )

    common_names = defaultdict(dict)
    for i_line, line in enumerate(lines):
        tokens = line.split(";")
        five_token_taxon_string = ";".join(tokens[1:6])
        if len(five_token_taxon_string.replace(";", "")) == 0:
            continue
        common_names[five_token_taxon_string].setdefault(tokens[6], []).append(
            i_line + 1
        )

    inconsistent = {
        taxon: names for taxon, names in common_names.items() if len(names) > 1
    }
    if len(inconsistent) > 0:
        details = []
        for taxon, names in inconsistent.items():
            name_list = ", ".join(
                f"'{name}' (line(s) {_join_numbers(numbers)})"
                for name, numbers in names.items()
            )
            details.append(f"{taxon}: {name_list}")
        raise ValueError(
            f"{len(inconsistent)} taxon string(s) have more than one common name in "
            f"labels file {labels_path}:\n" + "\n".join(details)
        )


def _read_label_list(labels_path: StrPath) -> set[str]:
    """Create a list of five-token labels from a file of seven-token labels.
    The resulting list includes all taxa in the input list, as well as all
    parents of those taxa.

    Args:
        geofence: global geofencing dict.  See module header for format information.
        labels_path: text file containing labels in seven-token format.

    Returns:
        Set of five-token labels.
    """

    with open(labels_path, mode="r", encoding="utf-8") as fp:
        lines = [line.strip() for line in fp.readlines()]
        _validate_label_lines(lines, labels_path)
        labels = set()
        for line in lines:
            label_parts = line.split(";")[1:6]
            for taxa_level_end in range(1, 6):
                new_label = ";".join(label_parts[:taxa_level_end]) + (
                    ";" * (5 - taxa_level_end)
                )
                labels.add(new_label)

    return labels


def download_wildlife_insights_taxonomy(
    output_path: Optional[StrPath], overwrite: bool = False
) -> StrPath:
    """Download the Wildlife Insights taxonomy file from the taxonomy
    API to a local .json file.

    Args:
        output_path:
            Path to write the taxonomy to; defaults to a file in system temp space.
        overwrite:
            Overwrite the taxonomy file if it exists.

    Returns:
        Path where the taxonomy file was downloaded (or already existed).
    """

    if not output_path:
        temp_dir = tempfile.gettempdir()
        wi_temp_path = os.path.join(temp_dir, "speciesnet")
        os.makedirs(wi_temp_path, exist_ok=True)
        output_path = os.path.join(wi_temp_path, "wi_taxonomy.json")

    if os.path.isfile(output_path) and (not overwrite):
        print(f"Bypassing download of existing file {output_path}")
        return output_path

    response = requests.get(wildlife_insights_taxonomy_url, stream=True, timeout=600)
    response.raise_for_status()
    with open(output_path, mode="wb") as fp:
        for chunk in response.iter_content(chunk_size=8192):
            fp.write(chunk)

    with open(output_path, mode="r", encoding="utf-8") as fp:
        wildlife_insights_taxonomy = json.load(fp)

    # We haven't implemented paging, make sure that's not an issue
    if wildlife_insights_taxonomy["meta"]["totalItems"] > wildlife_insights_page_size:
        raise NotImplementedError("Paging not implemented yet for WI taxonomy download")

    return output_path


def validate_release_taxonomy(
    taxonomy_path: StrPath, labels_path: Optional[StrPath] = None
):
    """Verify that taxonomy_path (typically taxonomy_release.txt) represents
    a valid taxonomy file.

    Specifically, assert if any of the following are false:

    * All lines are well-formatted seven-token taxonomy strings
    * Only expected duplicated taxa exist
    * Only expected non-taxonomic strings exist
    * Every line has a common name
    * All tokens in the labels file are also in the taxonomy file
      (if a labels file is provided)

    Args:
        taxonomy_path: .csv file to validate, typically taxonomy_releaase.txt
        labels_path: .txt file containing labels that must be in the taxonomy file

    Returns:
        list of valid five-token taxon strings
    """

    with open(taxonomy_path, "r", encoding="utf-8") as f:
        lines = f.readlines()
    lines = [s.strip() for s in lines]

    known_non_taxonomic_strings = set()

    # These non-taxonomic strings have empty values
    # for everything except "common name"
    known_non_taxonomic_strings.add(blank_string)
    known_non_taxonomic_strings.add(vehicle_string)
    known_non_taxonomic_strings.add(animal_string)

    # The "no cv result" string is structured differently;
    # every token is "no cv result"
    known_non_taxonomic_strings.add(no_cv_result_string)

    five_token_taxa = set()
    for line in lines:
        # Verify that this line is well-formatted
        assert line.islower()
        tokens = line.split(";")
        assert len(tokens) == 7
        assert (
            len(tokens[6].strip()) > 0
        ), f"Taxonomy file {taxonomy_path} has a line with no common name: {line}"
        five_token_taxon_string = ";".join(tokens[1:-1])
        # If this is a non-taxonomic string, make sure it's expected
        if (len(five_token_taxon_string.replace(";", "")) == 0) or (
            line == no_cv_result_string
        ):
            assert line in known_non_taxonomic_strings
            continue
        # If this is a duplicate, make sure it's expected
        if five_token_taxon_string in five_token_taxa:
            assert (
                five_token_taxon_string in known_duplicate_five_token_strings
            ), f"Unexpected duplicate taxon string: {five_token_taxon_string}"
        five_token_taxa.add(five_token_taxon_string)

    # If a label list is provided, make sure that every label is also in the
    # taxonomy file.
    if labels_path is not None:
        label_list = _read_label_list(labels_path)
        for label in label_list:
            # Non-taxonomic labels are OK
            if len(label.replace(";", "")) == 0:
                continue
            assert (
                label in five_token_taxa
            ), f"{label} is in the label list, but not in the taxonomy file"

    return sorted(list(five_token_taxa))


def generate_release_taxonomy_from_label_list(
    labels_path: StrPath, output_path: StrPath
):
    """Generates taxonomy_release.txt (the list of taxa that might
    be produced by the ensemble) from the labels.txt file (the list of
    model classes).  The taxonomy list is just the set of categories in
    the labels file, plus their parent taxa, which have to be retrieved
    from the public WI taxonomy.

    This is not related to geofencing, but it is part of the release process,
    which is why it's in this module.

    Args:
        labels_path: text file containing labels in seven-token format.
        output_path: the release taxonomy file, containing labels in seven-token
            format.
    """

    ## Download the WI taxonomy

    taxonomy_path = download_wildlife_insights_taxonomy(output_path=None)

    with open(taxonomy_path, mode="r", encoding="utf-8") as fp:
        wi_taxonomy = json.load(fp)

    # wi_taxononmy['data'] is a list of items that look like:
    """
        {'id': 2000003,
        'class': 'Mammalia',
        'order': 'Rodentia',
        'family': 'Abrocomidae',
        'genus': 'Abrocoma',
        'species': 'bennettii',
        'authority': 'Waterhouse, 1837',
        'commonNameEnglish': "Bennett's Chinchilla Rat",
        'taxonomyType': 'biological',
        'uniqueIdentifier': '7a6c93a5-bdf7-4182-82f9-7a67d23f7fe1'}
    """

    ## Map five-token taxon strings to entities in the WI taxonomy

    # For example:
    #
    # 'mammalia;chiroptera;emballonuridae;diclidurus;ingens': {'id': 2001323 ...}
    five_token_taxon_string_to_wi_taxon_info = {}

    for item in wi_taxonomy["data"]:
        fields = []
        levels = ["class", "order", "family", "genus", "species"]
        for level in levels:
            if item[level] is None:
                fields.append("")
            else:
                s = item[level].lower().strip()
                if s in taxonomic_replacements:
                    s = taxonomic_replacements[s]
                fields.append(s)
        # If there is no value for the class, this is not an animal, it's
        # something like "fire" or "no cv result"
        if len(fields[0]) == 0:
            print(f"Skipping non-animal taxon {item['commonNameEnglish']}")
            continue

        # This is a five-token taxon string
        taxon_string = ";".join(fields)

        # We only want to map each five-token taxon string to a single item,
        # so if this five-token taxon string has already appeared, choose
        # the more recently-updated item.
        if taxon_string in five_token_taxon_string_to_wi_taxon_info:
            old_item = five_token_taxon_string_to_wi_taxon_info[taxon_string]
            # The field "updatedAt" is a datetime string, e.g.
            # "2025-11-07T22:12:45.929Z".  Between "item" and
            # "old_item", set five_token_taxon_string_to_wi_taxon_info[taxon_string]
            # to the one with the more recent value for "updatedAt".
            if item["updatedAt"] > old_item["updatedAt"]:
                print(
                    "Warning: replacing {} with {} for {}".format(
                        old_item["commonNameEnglish"],
                        item["commonNameEnglish"],
                        taxon_string,
                    )
                )
                five_token_taxon_string_to_wi_taxon_info[taxon_string] = item
        else:
            five_token_taxon_string_to_wi_taxon_info[taxon_string] = item

    ## Read the labels file

    # The labels file is a list of seven-token taxon strings, e.g.:
    #
    # 32809fe1-a183-45a0-9dcf-f9d900193a6e;aves;coraciiformes;momotidae;momotus;mexicanus;russet-crowned motmot
    with open(labels_path, mode="r", encoding="utf-8") as fp:
        seven_token_taxon_strings_in_label_file = [
            line.strip() for line in fp.readlines()
        ]
    _validate_label_lines(seven_token_taxon_strings_in_label_file, labels_path)

    # The output file (typically taxonomy_release.txt) need to contain the parents of everything in the
    # label file, so, map the parents of every taxon in the labels file into the WI taxonomy.

    non_taxonomic_strings_in_labels_file = set()

    # This maps the five-token taxon strings in the labels file to seven-token taxon strings, e.g.:
    #
    # {'aves;coraciiformes;momotidae;momotus;mexicanus':
    # '32809fe1-a183-45a0-9dcf-f9d900193a6e;aves;coraciiformes;momotidae;momotus;mexicanus;russet-crowned motmot'}
    five_token_taxon_strings_in_labels_file = {}
    for seven_token_taxon_string in seven_token_taxon_strings_in_label_file:
        tokens = seven_token_taxon_string.split(";")
        assert len(tokens) == 7
        taxon_string = ";".join(tokens[1:6])
        if len(taxon_string.replace(";", "")) == 0:
            print(f"Ignoring non-taxonomic string {seven_token_taxon_string}\n")
            non_taxonomic_strings_in_labels_file.add(seven_token_taxon_string)
            continue
        if taxon_string in five_token_taxon_strings_in_labels_file:
            print(
                f"Warning: taxon {taxon_string} appears multiple times in the labels file:"
            )
            print(f"{seven_token_taxon_string}")
            print(f"{five_token_taxon_strings_in_labels_file[taxon_string]}")
            print("")
            continue
        five_token_taxon_strings_in_labels_file[taxon_string] = seven_token_taxon_string

    ## Find taxa in the labels file whose parents aren't also in the labels file
    #
    # ...and fill in those parents from the WI taxonomy.

    # Keys are the taxon strings we'll add from the WI taxonomy, representing all
    # the parents of the taxa in the labels file that were not already in the labels
    # file.  Values are the corresponding seven-token strings.
    five_token_parent_identifier_strings = {}

    for taxon_string in tqdm(five_token_taxon_strings_in_labels_file):
        # [taxon_string] is a five-token taxon string representing one of SpeciesNet's
        # output categories.  Generate all of its parents, and if they're not also a
        # SpeciesNet category, find the corresponding taxon information from the WI
        # taxonomy.
        parent_taxa = _generate_parent_taxon_strings(taxon_string)
        for parent_taxon_string in parent_taxa:

            # If this parent taxon is itself a SpeciesNet output category, skip it
            if parent_taxon_string in five_token_taxon_strings_in_labels_file:
                continue

            # If this parent taxon was already added because it had another child,
            # skip it
            if parent_taxon_string in five_token_parent_identifier_strings:
                continue

            # A small number of taxa in the Wildlife Insights taxonomy are
            # "missing", in the sense that x's children are present, but x is
            # not.  We still include these in the SpeciesNet taxonomy file,
            # with a GUID derived from the taxon string, so the GUID is the
            # same every time we build the taxonomy file.
            if parent_taxon_string not in five_token_taxon_string_to_wi_taxon_info:
                print(
                    f"Warning: expected taxon {parent_taxon_string} not in WI taxonomy"
                )
                guid = str(uuid.uuid5(made_up_guid_namespace, parent_taxon_string))
                taxon_info = {}
                taxon_info["uniqueIdentifier"] = guid
                taxon_info["commonNameEnglish"] = ""
            else:
                taxon_info = five_token_taxon_string_to_wi_taxon_info[
                    parent_taxon_string
                ]
            guid = taxon_info["uniqueIdentifier"]
            if taxon_info["commonNameEnglish"] is not None:
                common = taxon_info["commonNameEnglish"].lower().strip()
            else:
                common = ""
            # Everything in the taxonomy file needs a common name, so if the WI
            # taxonomy doesn't have one for this parent taxon, make one up (e.g.
            # "felidae family").
            if len(common) == 0:
                common = _generic_common_name(parent_taxon_string)
            # By convention, genus-level taxa are named "[genus] species", but
            # the WI taxonomy sometimes uses "[genus] genus".
            parent_tokens = parent_taxon_string.split(";")
            is_genus_level = (len(parent_tokens[3]) > 0) and (
                len(parent_tokens[4]) == 0
            )
            if is_genus_level and common.endswith(" genus"):
                new_common = common[: -len(" genus")] + " species"
                print(
                    f"Warning: renaming genus-level common name '{common}' to "
                    f"'{new_common}' for {parent_taxon_string}"
                )
                common = new_common
            identifier_string = guid + ";" + parent_taxon_string + ";" + common
            five_token_parent_identifier_strings[parent_taxon_string] = (
                identifier_string
            )

    seven_token_parent_identifier_strings = (
        five_token_parent_identifier_strings.values()
    )
    print(
        "Adding {} new parent identifier strings".format(
            len(seven_token_parent_identifier_strings)
        )
    )

    # Merge the taxon strings from the labels file with the parent taxon strings
    # that we need to add
    merged_seven_token_taxon_strings = set(
        seven_token_taxon_strings_in_label_file
    ) | set(seven_token_parent_identifier_strings)

    seven_token_parent_identifier_strings_set = set(
        seven_token_parent_identifier_strings
    )
    seven_token_taxon_strings_in_label_file_set = set(
        seven_token_taxon_strings_in_label_file
    )

    # Verify that none of the strings we're adding were already in the labels file
    for s in seven_token_taxon_strings_in_label_file:
        assert (
            s not in seven_token_parent_identifier_strings_set
        ), "String {} is in the label file, but is also being added as a parent taxon".format(
            s
        )
    for s in seven_token_parent_identifier_strings:
        assert (
            s not in seven_token_taxon_strings_in_label_file_set
        ), "String {} is being added as a parent taxon, but is also in the label file".format(
            s
        )

    assert len(merged_seven_token_taxon_strings) == len(
        seven_token_taxon_strings_in_label_file
    ) + len(
        seven_token_parent_identifier_strings
    ), "Merged/individual taxon list mismatch"

    ## Make sure that five-token strings are unique, except for known duplicates
    #
    # This will not include non-taxonomic strings ('vehicle','blank','animal').
    #
    # For known duplicates, keep the first line in the labels file, so the output
    # doesn't depend on the order in which we visit the lines.
    five_token_taxon_to_seven_token_taxon = {}

    ordered_seven_token_taxon_strings = list(
        seven_token_taxon_strings_in_label_file
    ) + sorted(seven_token_parent_identifier_strings)

    for seven_token_taxon_string in ordered_seven_token_taxon_strings:
        tokens = seven_token_taxon_string.split(";")
        assert len(tokens) == 7
        five_token_taxon_string = ";".join(tokens[1:-1])
        # Skip non-taxonomic entities
        if len(five_token_taxon_string.replace(";", "")) == 0:
            print(f"Skipping non-taxonomic category {seven_token_taxon_string}")
            continue
        if (five_token_taxon_string in five_token_taxon_to_seven_token_taxon) and (
            five_token_taxon_string not in known_duplicate_five_token_strings
        ):
            raise ValueError(
                "Five-token taxon string {} is mapped to multiple seven-token strings:\n{}\n{}\n".format(
                    five_token_taxon_string,
                    seven_token_taxon_string,
                    five_token_taxon_to_seven_token_taxon[five_token_taxon_string],
                )
            )
        if five_token_taxon_string in five_token_taxon_to_seven_token_taxon:
            continue
        five_token_taxon_to_seven_token_taxon[five_token_taxon_string] = (
            seven_token_taxon_string
        )

    assert len(set(five_token_taxon_to_seven_token_taxon.values())) == len(
        five_token_taxon_to_seven_token_taxon
    )

    ## Add non-taxonomic strings that belong in the output taxonomy file

    # The WI taxonomy includes a variety of other non-taxonomic labels; these
    # are the only ones we want to include in the output labels file.
    assert vehicle_string in non_taxonomic_strings_in_labels_file
    assert blank_string in non_taxonomic_strings_in_labels_file
    non_taxonomic_strings_in_output_taxonomy = set(non_taxonomic_strings_in_labels_file)
    non_taxonomic_strings_in_output_taxonomy.add(animal_string)

    output_taxa = list(five_token_taxon_to_seven_token_taxon.values()) + list(
        non_taxonomic_strings_in_output_taxonomy
    )
    assert len(output_taxa) == len(five_token_taxon_to_seven_token_taxon) + len(
        non_taxonomic_strings_in_output_taxonomy
    )

    # The only non-taxonomic string we want to add that *isn't* in SpeciesNet's
    # output is "no cv result"
    output_taxa.append(no_cv_result_string)

    ## Write taxonomy file

    # Sort taxa by name, rather than by GUID.
    output_taxa_sorted = sorted(output_taxa, key=lambda x: x.split(";")[1:])

    print(f"Writing taxonomy file to {output_path}")
    with open(output_path, mode="w", encoding="utf-8") as f:
        for s in output_taxa_sorted:
            f.write(s + "\n")

    validate_release_taxonomy(output_path)


def main(argv: list[str]) -> None:
    del argv

    generate_release_taxonomy_from_label_list(
        labels_path=_LABELS_FILE.value, output_path=_OUTPUT.value
    )
    validate_release_taxonomy(_OUTPUT.value, _LABELS_FILE.value)


if __name__ == "__main__":
    app.run(main)
