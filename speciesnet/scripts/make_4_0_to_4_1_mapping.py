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

"""Generates speciesnet_4.0_to_4.1_mapping.txt.

For each of the 2498 SpeciesNet 4.0 output categories (in index order), the mapping
file contains the best-matching line from the 4.1 labels file, or from the 4.1
taxonomy file when no 4.1 label matches.

Matching order:

* an identical line in the 4.1 labels file
* non-taxonomic labels (blank/vehicle), by GUID
* manual decisions (MANUAL_MATCHES)
* an exact five-token match to a 4.1 label
* a GUID match to a 4.1 label
* a synonym (SYNONYMS) that matches a 4.1 label
* an exact five-token or GUID match in the 4.1 taxonomy
* invertebrates map to "animal"
* otherwise, roll up to the nearest ancestor present in the 4.1 taxonomy

A few five-token strings appear on more than one line (with different GUIDs).  When
matching by five-token string, the first such line is used.  It's an error if those
lines have different common names.

Run from the root of the SpeciesNet repo, after building the 4.1 taxonomy file:

python -m speciesnet.scripts.make_4_0_to_4_1_mapping
"""

import collections
from typing import Optional

LABELS_4_0 = (
    "data/model_package/4.0/always_crop_99710272_22x8_v12_epoch_00148.labels.txt"
)
LABELS_4_1 = "data/model_package/4.1/labels_4.1.0_20261201_normalized.txt"
TAXONOMY_4_1 = "data/model_package/4.1/taxonomy_release_4.1.txt"
OUTPUT = "data/model_package/4.1/speciesnet_4.0_to_4.1_mapping.txt"

# Manual decisions: 4.0 five-token string -> 4.1 five-token string
MANUAL_MATCHES = {
    "aves;columbiformes;columbidae;stigmatopelia;chinensis": (
        "aves;columbiformes;columbidae;spilopelia;"
    ),
    "aves;passeriformes;pittidae;pitta;guajana": (
        "aves;passeriformes;pittidae;hydrornis;"
    ),
    "aves;passeriformes;pittidae;hydrornis;guajanus": (
        "aves;passeriformes;pittidae;hydrornis;"
    ),
    "mammalia;primates;callitrichidae;saguinus;melanoleucus": (
        "mammalia;primates;callitrichidae;saguinus;weddelli"
    ),
    "mammalia;carnivora;ursidae;ursus;arctos horribilis": (
        "mammalia;carnivora;ursidae;ursus;arctos"
    ),
}

# Taxon renames between 4.0 and 4.1: 4.0 five-token string -> 4.1 five-token string
SYNONYMS = {
    "aves;passeriformes;muscicapidae;copsychus;malabaricus": (
        "aves;passeriformes;muscicapidae;kittacincla;malabarica"
    ),
}

# Classes whose 4.0 categories map to "animal" when nothing better matches
INVERTEBRATE_CLASSES = {
    "insecta",
    "arachnida",
    "diplopoda",
    "gastropoda",
    "malacostraca",
}

EXPECTED_4_0_CATEGORIES = 2498


def read_lines(path: str) -> list[str]:
    """Returns the non-empty lines of a text file."""

    with open(path, encoding="utf-8") as f:
        return [line.rstrip("\r\n") for line in f if line.strip()]


def five_token_string(line: str) -> str:
    return ";".join(line.split(";")[1:6])


def guid(line: str) -> str:
    return line.split(";")[0]


def common_name(line: str) -> str:
    return line.split(";")[6]


def index_by_five_token_string(lines: list[str], path: str) -> dict[str, str]:
    """Maps each five-token string to the first line that has it."""

    index = {}
    for line in lines:
        taxon = five_token_string(line)
        if taxon == ";;;;":
            continue
        if taxon not in index:
            index[taxon] = line
        elif common_name(index[taxon]) != common_name(line):
            raise ValueError(
                f"{path}: taxon string {taxon} has more than one common name:\n"
                f"{index[taxon]}\n{line}"
            )
    return index


def main() -> None:
    labels_4_0 = read_lines(LABELS_4_0)
    labels_4_1 = read_lines(LABELS_4_1)
    taxonomy_4_1 = read_lines(TAXONOMY_4_1)

    labels_4_1_set = set(labels_4_1)
    taxonomy_4_1_set = set(taxonomy_4_1)
    labels_by_taxon = index_by_five_token_string(labels_4_1, LABELS_4_1)
    labels_by_guid = {guid(line): line for line in labels_4_1}
    taxonomy_by_taxon = index_by_five_token_string(taxonomy_4_1, TAXONOMY_4_1)
    taxonomy_by_guid = {guid(line): line for line in taxonomy_4_1}
    animal = next(line for line in taxonomy_4_1 if line.endswith(";;;;;;animal"))

    def lookup(taxon: str) -> Optional[str]:
        return labels_by_taxon.get(taxon) or taxonomy_by_taxon.get(taxon)

    def rollup(taxon: str) -> Optional[str]:
        tokens = taxon.split(";")
        for level in range(4, 0, -1):
            if not tokens[level]:
                continue
            ancestor = ";".join(tokens[:level] + [""] * (5 - level))
            if ancestor in taxonomy_by_taxon:
                return taxonomy_by_taxon[ancestor]
        return taxonomy_by_taxon.get(tokens[0] + ";;;;")

    output = []
    how = collections.Counter()
    for line in labels_4_0:
        taxon = five_token_string(line)
        line_guid = guid(line)
        class_name = taxon.split(";", maxsplit=1)[0]
        synonym = SYNONYMS.get(taxon)
        if line in labels_4_1_set:
            match, method = line, "identical"
        elif not class_name:
            match, method = labels_by_guid[line_guid], "guid"
        elif taxon in MANUAL_MATCHES:
            match, method = lookup(MANUAL_MATCHES[taxon]), "manual"
        elif taxon in labels_by_taxon:
            match, method = labels_by_taxon[taxon], "exact"
        elif line_guid in labels_by_guid:
            match, method = labels_by_guid[line_guid], "guid"
        elif synonym in labels_by_taxon:
            match, method = labels_by_taxon[synonym], "synonym"
        elif taxon in taxonomy_by_taxon:
            match, method = taxonomy_by_taxon[taxon], "exact (taxonomy)"
        elif line_guid in taxonomy_by_guid:
            match, method = taxonomy_by_guid[line_guid], "guid (taxonomy)"
        elif class_name in INVERTEBRATE_CLASSES:
            match, method = animal, "invertebrate->animal"
        else:
            match, method = rollup(taxon), "rollup"
        if match is None:
            raise ValueError(f"No match for 4.0 category {line}")
        output.append(match)
        how[method] += 1
        if method == "rollup":
            n_levels = len([t for t in five_token_string(match).split(";") if t])
            how["rollup to " + ["class", "order", "family", "genus"][n_levels - 1]] += 1

    assert len(output) == len(labels_4_0) == EXPECTED_4_0_CATEGORIES
    assert all(m in labels_4_1_set or m in taxonomy_4_1_set for m in output)

    with open(OUTPUT, "w", encoding="utf-8", newline="\n") as f:
        f.write("\n".join(output) + "\n")

    print(how)
    n_in_labels = sum(m in labels_4_1_set for m in output)
    print(
        f"targets in 4.1 labels: {n_in_labels}, "
        f"taxonomy-only: {len(output) - n_in_labels}"
    )
    print(f"distinct targets: {len(set(output))}")
    print(f"Wrote {OUTPUT}")


if __name__ == "__main__":
    main()
