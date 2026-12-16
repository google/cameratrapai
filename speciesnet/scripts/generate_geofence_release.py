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

"""Generates the geofence file that ships with a model (the "release" geofence) from
the geofence file we maintain by hand (the "source" geofence).

There is one source geofence per model version (e.g. data/geofence_4.1.json).  The
process is the same for every model version.

# Source geofence format

A source geofence is a .json dict.  Keys are five-token taxon strings (class, order,
family, genus, species), and values specify where the taxon is allowed:

    "aves;accipitriformes;accipitridae;accipiter;soloensis": {
        "allow": {
            "RUS": [],
            "THA": [],
            "USA": ["AK"]
        }
    },
    "mammalia;carnivora;canidae;canis;familiaris": {
        "allow": "everywhere"
    }

* Countries are three-letter ISO 3166-1 codes.  The list after each country contains
  the states where the taxon is allowed, or is empty if the taxon is allowed in the
  whole country.  States are only supported for the USA.
* "everywhere" means exactly that.  A taxon is never allowed everywhere by accident:
  empty allow lists and missing taxa are errors.
* There are no "block" rules.  To block a taxon somewhere, don't allow it there.

Taxa can be at any level (species, genus, family, order, or class), because the model
predicts taxa at all of those levels.  A taxon is allowed in the release geofence:

* everywhere its own source entry says, and
* everywhere that any taxon beneath it is allowed, including at the state level.  E.g.
  if an armadillo species is only allowed in Texas, that makes the armadillo family
  allowed in Texas, but not in Minnesota.

This means that an entry for a genus, family, order, or class only needs to list places
*in addition to* the places where the taxa beneath it are allowed.  This is typically
because other members of that group live there, but the model can't predict them.  E.g.
if the model can't predict any of the bat species that live in Oregon, the entry for
the bat order should include Oregon.  If all the places where a genus/family/order/class
should be allowed are covered by the taxa beneath it, it doesn't need an entry.

Don't list places that are already covered by the taxa beneath an entry: if you do, and
one of those taxa is later corrected, the correction won't reach the parent.  This
script prints a warning when that happens.  The exception is "everywhere": an entry
that says "everywhere" only gets a warning if the taxa beneath it are also allowed
everywhere, because it's normal for them to cover some of the world.

# Release geofence format

The release geofence contains an explicit "allow" rule for every taxon the model can
predict, and for every parent of those taxa.  See geofence_utils.py for how these rules
are used.  When the country is "USA" and no state is specified, a taxon is allowed if
it's allowed in at least one state.

# Example

python -m speciesnet.scripts.generate_geofence_release \
    --source data/geofence_4.1.json \
    --labels_file data/model_package/4.1/labels_4.1.0_20261201_normalized.txt \
    --output data/model_package/4.1/geofence_release_4.1.json \
    --compare_to data/geofence_4.0.json
"""

import json
from pathlib import Path
from typing import Union

from absl import app
from absl import flags

_SOURCE = flags.DEFINE_string(
    "source",
    None,
    "Path to the source geofence (.json) for this model version",
    required=True,
)
_LABELS_FILE = flags.DEFINE_string(
    "labels_file",
    None,
    "Path to the model's labels file (.txt)",
    required=True,
)
_OUTPUT = flags.DEFINE_string(
    "output",
    None,
    "Output path for the release geofence (.json)",
    required=True,
)
_COMPARE_TO = flags.DEFINE_list(
    "compare_to",
    [],
    "Optional comma-separated list of source geofences for other model versions.  "
    "Species that are in both versions, but with different ranges, are printed as "
    "warnings.",
)

# Handy type aliases.
StrPath = Union[str, Path]

# Maps country codes to sets of states; an empty set means "the whole country".
Range = dict[str, set[str]]

EVERYWHERE = "everywhere"

# All ISO 3166-1 alpha-3 country codes.
ALL_COUNTRIES = frozenset("""
    ABW AFG AGO AIA ALA ALB AND ARE ARG ARM ASM ATA ATF ATG AUS AUT AZE BDI BEL BEN
    BES BFA BGD BGR BHR BHS BIH BLM BLR BLZ BMU BOL BRA BRB BRN BTN BVT BWA CAF CAN
    CCK CHE CHL CHN CIV CMR COD COG COK COL COM CPV CRI CUB CUW CXR CYM CYP CZE DEU
    DJI DMA DNK DOM DZA ECU EGY ERI ESH ESP EST ETH FIN FJI FLK FRA FRO FSM GAB GBR
    GEO GGY GHA GIB GIN GLP GMB GNB GNQ GRC GRD GRL GTM GUF GUM GUY HKG HMD HND HRV
    HTI HUN IDN IMN IND IOT IRL IRN IRQ ISL ISR ITA JAM JEY JOR JPN KAZ KEN KGZ KHM
    KIR KNA KOR KWT LAO LBN LBR LBY LCA LIE LKA LSO LTU LUX LVA MAC MAF MAR MCO MDA
    MDG MDV MEX MHL MKD MLI MLT MMR MNE MNG MNP MOZ MRT MSR MTQ MUS MWI MYS MYT NAM
    NCL NER NFK NGA NIC NIU NLD NOR NPL NRU NZL OMN PAK PAN PCN PER PHL PLW PNG POL
    PRI PRK PRT PRY PSE PYF QAT REU ROU RUS RWA SAU SDN SEN SGP SGS SHN SJM SLB SLE
    SLV SMR SOM SPM SRB SSD STP SUR SVK SVN SWE SWZ SXM SYC SYR TCA TCD TGO THA TJK
    TKL TKM TLS TON TTO TUN TUR TUV TWN TZA UGA UKR UMI URY USA UZB VAT VCT VEN VGB
    VIR VNM VUT WLF WSM YEM ZAF ZMB ZWE
    """.split())

# The 50 US states and DC.
US_STATES = frozenset("""
    AK AL AR AZ CA CO CT DC DE FL GA HI IA ID IL IN KS KY LA MA MD ME MI MN MO MS MT
    NC ND NE NH NJ NM NV NY OH OK OR PA RI SC SD TN TX UT VA VT WA WI WV WY
    """.split())


def get_parent_taxa(taxon: str) -> list[str]:
    """Returns all parents of a five-token taxon string, from lowest to highest.

    E.g. "aves;strigiformes;strigidae;;" returns ["aves;strigiformes;;;", "aves;;;;"].
    """

    tokens = [token for token in taxon.split(";") if token]
    return [
        ";".join(tokens[:n_tokens]) + ";" * (5 - n_tokens)
        for n_tokens in range(len(tokens) - 1, 0, -1)
    ]


def get_taxon_depth(taxon: str) -> int:
    """Returns 5 for a species, 4 for a genus, ... 1 for a class."""

    return sum(len(token) > 0 for token in taxon.split(";"))


def load_model_taxa(labels_path: StrPath) -> set[str]:
    """Loads the taxa that a model can predict, at all taxonomic levels.

    Args:
        labels_path: file containing one seven-token label per line.

    Returns:
        Set of five-token taxon strings.  Labels that aren't taxa (e.g. "blank") are
        not included.
    """

    taxa = set()
    with open(labels_path, mode="r", encoding="utf-8") as fp:
        for line in fp:
            tokens = line.strip().split(";")
            if len(tokens) != 7:
                raise ValueError(f"Invalid line in {labels_path}: {line}")
            if tokens[1]:
                taxa.add(";".join(tokens[1:6]))
    return taxa


def _reject_duplicate_keys(pairs: list[tuple]) -> dict:
    """Raises an error for duplicate .json keys, which Python otherwise ignores."""

    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"`{key}` appears more than once in the same .json dict")
        result[key] = value
    return result


def _parse_range(taxon: str, entry: dict) -> Range:
    """Validates one entry in a source geofence, and converts it to a Range."""

    if not isinstance(entry, dict) or set(entry) != {"allow"}:
        raise ValueError(f"The entry for `{taxon}` must contain only an `allow` rule")

    allow = entry["allow"]
    if allow == EVERYWHERE:
        return {country: set() for country in ALL_COUNTRIES}
    if not isinstance(allow, dict) or len(allow) == 0:
        raise ValueError(
            f"The allow rule for `{taxon}` must be a non-empty dict or `{EVERYWHERE}`"
        )

    for country, states in allow.items():
        if country not in ALL_COUNTRIES:
            raise ValueError(f"Invalid country code `{country}` for `{taxon}`")
        if not isinstance(states, list):
            raise ValueError(f"Rules for `{taxon}` in {country} must be a list")
        if states and country != "USA":
            raise ValueError(
                f"`{taxon}` has state-level rules for {country}, but states are only "
                "supported for the USA"
            )
        invalid_states = [state for state in states if state not in US_STATES]
        if invalid_states:
            raise ValueError(f"Invalid states for `{taxon}`: {invalid_states}")
        if len(set(states)) != len(states):
            raise ValueError(f"Duplicate states for `{taxon}`")

    return {country: set(states) for country, states in allow.items()}


def load_source_geofence(path: StrPath) -> dict[str, Range]:
    """Loads and validates a source geofence; see module header for format details."""

    with open(path, mode="r", encoding="utf-8") as fp:
        source = json.load(fp, object_pairs_hook=_reject_duplicate_keys)

    ranges = {}
    for taxon, entry in source.items():
        tokens = taxon.split(";")
        depth = get_taxon_depth(taxon)
        if len(tokens) != 5 or depth == 0 or not all(tokens[:depth]):
            raise ValueError(f"Invalid taxon string `{taxon}` in {path}")
        ranges[taxon] = _parse_range(taxon, entry)
    return ranges


def merge_ranges(a: Range, b: Range) -> Range:
    """Returns the places that are in either of two ranges."""

    merged = {}
    for country in a.keys() | b.keys():
        # An empty set means "the whole country", so it wins over a list of states.
        if a.get(country) == set() or b.get(country) == set():
            merged[country] = set()
            continue
        states = a.get(country, set()) | b.get(country, set())
        merged[country] = set() if states == US_STATES else states
    return merged


def is_everywhere(entry: Range) -> bool:
    """Returns whether [entry] allows every country, with no state restrictions."""

    return entry.keys() == ALL_COUNTRIES and not any(entry.values())


def find_redundant_places(entry: Range, covered: Range) -> list[str]:
    """Returns the places in [entry] that are already in [covered]."""

    redundant = []
    for country, states in entry.items():
        if country not in covered:
            continue
        if not covered[country]:
            redundant.append(country)
        else:
            redundant.extend(f"{country}:{s}" for s in states & covered[country])
    return sorted(redundant)


def generate_release_ranges(
    source: dict[str, Range], model_taxa: set[str]
) -> tuple[dict[str, Range], dict[str, list[str]]]:
    """Calculates where every taxon in the release geofence is allowed.

    Args:
        source: source geofence, as returned by load_source_geofence.
        model_taxa: taxa the model can predict, as returned by load_model_taxa.

    Returns:
        A tuple of:
        - a dict mapping taxa (the model's taxa and all of their parents) to ranges
        - a dict mapping taxa to places that are in their source entries, but don't
          need to be, because they're covered by the taxa beneath them.  Entries
          that allow a taxon everywhere are only included if the taxa beneath them
          are also allowed everywhere.

    Raises:
        ValueError: if the source geofence contains taxa that aren't relevant to this
            model, or doesn't provide a range for a taxon that needs one.
    """

    release_taxa = set(model_taxa)
    for taxon in model_taxa:
        release_taxa.update(get_parent_taxa(taxon))

    unknown_taxa = sorted(source.keys() - release_taxa)
    if unknown_taxa:
        raise ValueError(
            "These taxa are in the source geofence, but they aren't in the labels "
            "file, and they aren't parents of taxa in the labels file:\n"
            + "\n".join(unknown_taxa)
        )

    release = {}
    redundant_places = {}

    # Process the lowest levels first, so by the time we get to a taxon, everything
    # beneath it has already been added to its range.
    for taxon in sorted(release_taxa, key=lambda t: (-get_taxon_depth(t), t)):
        if taxon in source:
            covered = release.get(taxon, {})
            if is_everywhere(source[taxon]) and not is_everywhere(covered):
                redundant = []
            else:
                redundant = find_redundant_places(source[taxon], covered)
            if redundant:
                redundant_places[taxon] = redundant
            release[taxon] = merge_ranges(source[taxon], covered)
        if taxon in release:
            for parent in get_parent_taxa(taxon):
                release[parent] = merge_ranges(release[taxon], release.get(parent, {}))

    missing_taxa = sorted(release_taxa - release.keys())
    if missing_taxa:
        raise ValueError(
            "These taxa need entries in the source geofence, because there are no "
            "entries for them or for any taxa beneath them:\n" + "\n".join(missing_taxa)
        )

    return release, redundant_places


def find_different_species(a: dict[str, Range], b: dict[str, Range]) -> list[str]:
    """Returns species that are in two source geofences, with different ranges.

    Other taxonomic levels aren't compared, because their entries depend on which
    species each model can predict.
    """

    return sorted(
        taxon
        for taxon in a.keys() & b.keys()
        if get_taxon_depth(taxon) == 5 and a[taxon] != b[taxon]
    )


def save_release_geofence(release: dict[str, Range], output_path: StrPath) -> None:
    """Writes the release geofence in the format used by geofence_utils.py."""

    geofence = {
        taxon: {"allow": {country: sorted(states) for country, states in r.items()}}
        for taxon, r in release.items()
    }
    with open(output_path, mode="w", encoding="utf-8", newline="\n") as fp:
        json.dump(geofence, fp, indent=4, sort_keys=True)


def main(argv: list[str]) -> None:
    del argv

    source = load_source_geofence(_SOURCE.value)
    model_taxa = load_model_taxa(_LABELS_FILE.value)
    release, redundant_places = generate_release_ranges(source, model_taxa)

    for taxon, places in redundant_places.items():
        examples = ", ".join(places[:5]) + ("..." if len(places) > 5 else "")
        print(
            f"Warning: the entry for `{taxon}` includes {len(places)} place(s) that "
            f"are already covered by taxa beneath it: {examples}"
        )

    for other_path in _COMPARE_TO.value:
        for taxon in find_different_species(source, load_source_geofence(other_path)):
            print(f"Warning: `{taxon}` has a different range in {other_path}")

    save_release_geofence(release, _OUTPUT.value)
    print(
        f"Wrote {len(release)} taxa to {_OUTPUT.value} ({len(source)} source entries)"
    )


if __name__ == "__main__":
    app.run(main)
