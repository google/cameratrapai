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

# pylint: disable=missing-module-docstring,missing-function-docstring,missing-class-docstring,redefined-outer-name

import json

import pytest

from speciesnet.geofence_utils import should_geofence_animal_classification
from speciesnet.scripts.generate_geofence_release import ALL_COUNTRIES
from speciesnet.scripts.generate_geofence_release import find_different_species
from speciesnet.scripts.generate_geofence_release import generate_release_ranges
from speciesnet.scripts.generate_geofence_release import get_parent_taxa
from speciesnet.scripts.generate_geofence_release import load_model_taxa
from speciesnet.scripts.generate_geofence_release import load_source_geofence
from speciesnet.scripts.generate_geofence_release import save_release_geofence
from speciesnet.scripts.generate_geofence_release import US_STATES

ARMADILLO = "mammalia;cingulata;dasypodidae;dasypus;novemcinctus"
DASYPUS = "mammalia;cingulata;dasypodidae;dasypus;"
DASYPODIDAE = "mammalia;cingulata;dasypodidae;;"
CINGULATA = "mammalia;cingulata;;;"
MAMMALIA = "mammalia;;;;"
BATS = "mammalia;chiroptera;;;"
DOG = "mammalia;carnivora;canidae;canis;familiaris"


# A function that writes a source geofence (a dict or raw JSON text) to a file, then
# loads it.
@pytest.fixture
def load(tmp_path):
    # Writes the given source geofence to a file, then loads it.
    def fn(source):
        path = tmp_path / "source.json"
        text = source if isinstance(source, str) else json.dumps(source)
        path.write_text(text, encoding="utf-8")
        return load_source_geofence(path)

    return fn


@pytest.fixture
def allowed(tmp_path):
    """Checks a generated geofence using the same code we use at inference time."""

    # Saves the release geofence, then checks whether the taxon is allowed at the given
    # location.
    def fn(release, taxon, country, state=None):
        path = tmp_path / "release.json"
        save_release_geofence(release, path)
        geofence_map = json.loads(path.read_text(encoding="utf-8"))
        return not should_geofence_animal_classification(
            f"guid;{taxon};name", country, state, geofence_map, enable_geofence=True
        )

    return fn


# Verify that get_parent_taxa() lists every ancestor of a taxon, from closest to
# farthest, and none for a top-level taxon.
def test_get_parent_taxa() -> None:
    assert get_parent_taxa(ARMADILLO) == [DASYPUS, DASYPODIDAE, CINGULATA, MAMMALIA]
    assert not get_parent_taxa(MAMMALIA)


# Verify that load_model_taxa() reads the taxa from a labels file, skipping labels with
# no taxonomy.
def test_load_model_taxa(tmp_path) -> None:
    path = tmp_path / "labels.txt"
    path.write_text(f"1;{ARMADILLO};a\n2;{BATS};bat\n3;;;;;;blank\n", encoding="utf-8")
    assert load_model_taxa(path) == {ARMADILLO, BATS}


# Verify that a species allowed only in some US states makes its ancestors allowed only
# in those states too.
def test_states_propagate_to_parents_as_states(load, allowed) -> None:
    source = load({ARMADILLO: {"allow": {"MEX": [], "USA": ["TX"]}}})
    release, redundant = generate_release_ranges(source, {ARMADILLO})
    assert not redundant
    for taxon in [ARMADILLO, DASYPUS, DASYPODIDAE, CINGULATA, MAMMALIA]:
        assert allowed(release, taxon, "MEX")
        assert allowed(release, taxon, "USA", "TX")
        assert not allowed(release, taxon, "USA", "MN")
        assert not allowed(release, taxon, "CAN")


# Verify that a taxon allowed in any US state is also allowed in the USA when no state
# is given.
def test_allowed_in_usa_without_state_if_allowed_in_any_state(load, allowed) -> None:
    source = load({ARMADILLO: {"allow": {"USA": ["TX"]}}})
    release, _ = generate_release_ranges(source, {ARMADILLO})
    for taxon in [ARMADILLO, DASYPUS, DASYPODIDAE, CINGULATA, MAMMALIA]:
        assert allowed(release, taxon, "USA")


# Verify that an entry for a higher-level taxon is combined with its descendants'
# ranges, without being pushed down to the descendants.
def test_parent_entries_add_to_children(load, allowed) -> None:
    source = load(
        {
            ARMADILLO: {"allow": {"USA": ["TX"]}},
            DASYPODIDAE: {"allow": {"BRA": [], "USA": ["FL"]}},
        }
    )
    release, redundant = generate_release_ranges(source, {ARMADILLO})
    assert not redundant
    assert release[ARMADILLO] == release[DASYPUS] == {"USA": {"TX"}}
    for taxon in [DASYPODIDAE, CINGULATA, MAMMALIA]:
        assert release[taxon] == {"USA": {"FL", "TX"}, "BRA": set()}
    assert not allowed(release, DASYPUS, "USA", "FL")


# Verify that model taxa above species level get release ranges, and so do their
# ancestors.
def test_model_taxa_above_species_level(load) -> None:
    source = load({BATS: {"allow": {"GBR": []}}})
    release, _ = generate_release_ranges(source, {BATS})
    assert release == {BATS: {"GBR": set()}, MAMMALIA: {"GBR": set()}}


# Verify that when a taxon is allowed in a whole country, that overrides state-level
# ranges from its other descendants.
def test_whole_country_wins_over_states(load) -> None:
    source = load(
        {
            ARMADILLO: {"allow": {"USA": ["TX"]}},
            DASYPUS: {"allow": {"USA": []}},
            BATS: {"allow": {"USA": ["OR"]}},
        }
    )
    release, _ = generate_release_ranges(source, {ARMADILLO, BATS})
    assert release[DASYPUS] == release[MAMMALIA] == {"USA": set()}


# Verify that a taxon allowed in every US state is treated as allowed in the whole
# country.
def test_all_states_become_whole_country(load) -> None:
    source = load(
        {
            ARMADILLO: {"allow": {"USA": ["TX"]}},
            DASYPUS: {"allow": {"USA": sorted(US_STATES - {"TX"})}},
        }
    )
    release, _ = generate_release_ranges(source, {ARMADILLO})
    assert release[DASYPUS] == {"USA": set()}


# Verify that an "everywhere" entry allows a taxon in every country, without affecting
# unrelated taxa.
def test_everywhere(load, allowed) -> None:
    release, _ = generate_release_ranges(
        load({DOG: {"allow": "everywhere"}, BATS: {"allow": {"GBR": []}}}), {DOG, BATS}
    )
    assert release[DOG].keys() == ALL_COUNTRIES
    assert allowed(release, MAMMALIA, "USA", "OR")
    assert not allowed(release, BATS, "USA", "OR")


# Verify that places in a taxon's entry that are already implied by its descendants are
# reported as redundant.
def test_redundant_places(load) -> None:
    source = load(
        {
            ARMADILLO: {"allow": {"MEX": [], "USA": ["TX"]}},
            DASYPUS: {"allow": {"BRA": [], "MEX": [], "USA": ["FL", "TX"]}},
        }
    )
    _, redundant = generate_release_ranges(source, {ARMADILLO})
    assert redundant == {DASYPUS: ["MEX", "USA:TX"]}


# Verify that an "everywhere" entry is only reported as redundant when all of its
# descendants are allowed everywhere.
def test_redundant_everywhere(load) -> None:
    # An "everywhere" entry is only redundant if everything beneath it is everywhere
    source = {ARMADILLO: {"allow": {"MEX": []}}, DASYPUS: {"allow": "everywhere"}}
    _, redundant = generate_release_ranges(load(source), {ARMADILLO})
    assert not redundant

    source[ARMADILLO] = {"allow": "everywhere"}
    _, redundant = generate_release_ranges(load(source), {ARMADILLO})
    assert redundant == {DASYPUS: sorted(ALL_COUNTRIES)}


# Verify that model taxa with no entry, and entries for taxa that aren't in the model,
# are both errors.
def test_missing_and_unknown_taxa(load) -> None:
    source = load({ARMADILLO: {"allow": {"MEX": []}}})
    with pytest.raises(ValueError, match="need entries"):
        generate_release_ranges(source, {ARMADILLO, BATS})
    with pytest.raises(ValueError, match="aren't in the labels file"):
        generate_release_ranges(source, {BATS})


# Verify that malformed geofence entries are rejected when loading.
@pytest.mark.parametrize(
    "entry",
    [
        {},
        {"allow": {}},
        {"allow": "world"},
        {"allow": {"MEX": []}, "block": {"USA": []}},
        {"allow": {"XXX": []}},
        {"allow": {"USA": ["XX"]}},
        {"allow": {"USA": ["TX", "TX"]}},
        {"allow": {"CAN": ["ON"]}},
        {"allow": {"USA": "TX"}},
    ],
)
def test_invalid_entries(load, entry) -> None:
    with pytest.raises(ValueError):
        load({ARMADILLO: entry})


# Verify that malformed taxa are rejected when loading.
@pytest.mark.parametrize("taxon", ["mammalia", ";;;;", "mammalia;;dasypodidae;;"])
def test_invalid_taxa(load, taxon) -> None:
    with pytest.raises(ValueError):
        load({taxon: {"allow": {"MEX": []}}})


# Verify that a taxon that appears more than once in the source file is rejected.
def test_duplicate_taxa(load) -> None:
    entry = f'"{ARMADILLO}": {{"allow": {{"MEX": []}}}}'
    with pytest.raises(ValueError, match="more than once"):
        load(f"{{{entry}, {entry}}}")


# Verify that find_different_species() lists only the species (not higher taxa) whose
# ranges differ between two geofences.
def test_find_different_species(load) -> None:
    a = load({ARMADILLO: {"allow": {"MEX": []}}, DASYPUS: {"allow": {"BRA": []}}})
    b = load({ARMADILLO: {"allow": {"MEX": []}}, DASYPUS: {"allow": {"PER": []}}})
    c = load({ARMADILLO: {"allow": {"USA": []}}})
    assert not find_different_species(a, b)
    assert find_different_species(a, c) == [ARMADILLO]
