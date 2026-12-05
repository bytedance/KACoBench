# SPDX-License-Identifier: MIT
# Ported and modified from Microsoft Graphormer and OGB 1.3.2.
# Copyright (c) Microsoft Corporation; Copyright (c) 2019 OGB Team.
# MIT: see THIRD_PARTY_LICENSES/{Graphormer,OGB}.txt and THIRD_PARTY_NOTICES.md.

"""Modern, dependency-minimal port of the frozen Graphormer preprocessing.

The feature vocabulary is the OGB 1.3.2 ``ogb.utils.features`` vocabulary.
The shortest-path and collation rules are direct ports of Microsoft Graphormer
revision b8ef0317 (``wrapper.py``, ``algos.pyx``, and ``collator.py``).
Only RDKit is required to decode SMILES; OGB, PyG, DGL, and Cython are not.
"""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
from typing import Any, Sequence


FEATURE_OFFSET = 512
UNREACHABLE = 510

_ATOMIC_NUMBERS = tuple(range(1, 119)) + ("misc",)
_CHIRALITY = (
    "CHI_UNSPECIFIED",
    "CHI_TETRAHEDRAL_CW",
    "CHI_TETRAHEDRAL_CCW",
    "CHI_OTHER",
)
_DEGREES = tuple(range(11)) + ("misc",)
_FORMAL_CHARGES = tuple(range(-5, 6)) + ("misc",)
_NUM_H = tuple(range(9)) + ("misc",)
_RADICAL_ELECTRONS = tuple(range(5)) + ("misc",)
_HYBRIDIZATIONS = ("SP", "SP2", "SP3", "SP3D", "SP3D2", "misc")
_BOND_TYPES = ("SINGLE", "DOUBLE", "TRIPLE", "AROMATIC", "misc")
_BOND_STEREO = (
    "STEREONONE",
    "STEREOZ",
    "STEREOE",
    "STEREOCIS",
    "STEREOTRANS",
    "STEREOANY",
)


@dataclass(frozen=True)
class RawGraph:
    node_features: tuple[tuple[int, ...], ...]
    directed_edges: tuple[tuple[int, int], ...]
    edge_features: tuple[tuple[int, ...], ...]


@dataclass(frozen=True)
class ProcessedGraph:
    index: int
    x: Any
    attn_bias: Any
    attn_edge_type: Any
    spatial_pos: Any
    in_degree: Any
    out_degree: Any
    edge_input: Any


@dataclass(frozen=True)
class _LegacyFeaturePatch:
    smiles: str
    modern_sha256: str
    official_sha256: str
    member: str
    item_index: int
    feature_index: int
    modern_value: int
    official_value: int


# RDKit changed four conjugation decisions and one sulfur hybridization result
# across 2021.09.3 -> 2025.09.5 for this frozen panel.  The adapter is bound to
# exact IDs, SMILES, and before/after row hashes so it cannot silently rewrite
# another molecule or a future RDKit interpretation.
_RDKIT_2021_FEATURE_PATCHES = {
    "pcqm4mv2_ebce98477b7703f1110b550585bcf5f3": _LegacyFeaturePatch(
        "O=c1sc2c(s1)S[C@@H](C(=O)S2)C",
        "74b7f6e1e2a518dc8e14b93342d80dc4e07f05f4e0edfa13a8bce9e5c9aac4cf",
        "e813260b9090d849223f83885a3413dcc18b9f0fe923027b95ca44ea0722f953",
        "edge",
        0,
        2,
        0,
        1,
    ),
    "pcqm4mv2_561e903b7ffbd0a7bef467867470341f": _LegacyFeaturePatch(
        "O=c1sc2c(s1)SCS2",
        "a1fa50d7d7b6e3a6d42f28965421adaea8f1aaf73c5c98eb7b74710b4e38fed5",
        "34cd2b8b60e62599003fb7ade17ce5fc84d65d4206ad165736f6c546e169891a",
        "edge",
        0,
        2,
        0,
        1,
    ),
    "pcqm4mv2_fb5590fb8efa25c91975a8143d577fa0": _LegacyFeaturePatch(
        "[O][S@]1(CCCC[N]1)c1ccccc1",
        "89f41c1f7f02776abf7d3f1a1dd4bbacd555b2b810d9d9acc74307d38648dd2b",
        "70f5d5ffce23d506afe692e1a1d749716a7d561784b7130e8e05056ee4fce692",
        "node",
        1,
        6,
        2,
        3,
    ),
    "pcqm4mv2_95c3646322d2b14c2a64ace6eb66a2e6": _LegacyFeaturePatch(
        "O=c1sccs1",
        "17916f4ce748b52b5f902d918bae68a01ad851b797fbd4c992d99f33751e64e8",
        "f99ff0107db66e8a51cf0411ce8e6a16d5159f3d8cefc8fd8249b2aee10ebfea",
        "edge",
        0,
        2,
        0,
        1,
    ),
    "pcqm4mv2_65a6297ee231df405bfd9cba2121a27e": _LegacyFeaturePatch(
        "N#Cc1sc(=O)sc1C#N",
        "f508a1d19af06c5cbd9166f330bf7ae2e5146b0ae0b1b2051b70671aa6dca608",
        "dc0886429361a00e8cc7c2e837eeb1a55fa1ca17cbf31892aa80b8bbf02d0f10",
        "edge",
        8,
        2,
        0,
        1,
    ),
}


def _safe_index(values: tuple[Any, ...], value: Any) -> int:
    try:
        return values.index(value)
    except ValueError:
        return len(values) - 1


def _atom_features(atom: Any) -> tuple[int, ...]:
    return (
        _safe_index(_ATOMIC_NUMBERS, atom.GetAtomicNum()),
        _CHIRALITY.index(str(atom.GetChiralTag())),
        _safe_index(_DEGREES, atom.GetTotalDegree()),
        _safe_index(_FORMAL_CHARGES, atom.GetFormalCharge()),
        _safe_index(_NUM_H, atom.GetTotalNumHs()),
        _safe_index(_RADICAL_ELECTRONS, atom.GetNumRadicalElectrons()),
        _safe_index(_HYBRIDIZATIONS, str(atom.GetHybridization())),
        (False, True).index(atom.GetIsAromatic()),
        (False, True).index(atom.IsInRing()),
    )


def _bond_features(bond: Any) -> tuple[int, ...]:
    return (
        _safe_index(_BOND_TYPES, str(bond.GetBondType())),
        _BOND_STEREO.index(str(bond.GetStereo())),
        (False, True).index(bond.GetIsConjugated()),
    )


def smiles_to_raw_graph(smiles: str) -> RawGraph:
    """Match OGB 1.3.2 ``smiles2graph(smiles, removeHs=True)``."""

    if type(smiles) is not str or not smiles:
        raise ValueError("SMILES must be a non-empty string")
    try:
        from rdkit import Chem
    except ImportError as exc:
        raise RuntimeError("Graphormer SMILES conversion requires RDKit") from exc
    molecule = Chem.MolFromSmiles(smiles)
    if molecule is None:
        raise ValueError("RDKit rejected the frozen SMILES")
    nodes = tuple(_atom_features(atom) for atom in molecule.GetAtoms())
    edges: list[tuple[int, int]] = []
    features: list[tuple[int, ...]] = []
    for bond in molecule.GetBonds():
        source = bond.GetBeginAtomIdx()
        target = bond.GetEndAtomIdx()
        feature = _bond_features(bond)
        edges.extend(((source, target), (target, source)))
        features.extend((feature, feature))
    return RawGraph(nodes, tuple(edges), tuple(features))


def raw_graph_record_sha256(molecule_id: str, graph: RawGraph) -> str:
    record = {
        "directed_edges": graph.directed_edges,
        "edge_features": graph.edge_features,
        "molecule_id": molecule_id,
        "node_features": graph.node_features,
    }
    payload = json.dumps(
        record, ensure_ascii=True, separators=(",", ":"), sort_keys=True
    ).encode("ascii")
    return hashlib.sha256(payload).hexdigest()


def restore_rdkit_2021_features(
    molecule_id: str, smiles: str, graph: RawGraph
) -> RawGraph:
    """Restore exact RDKit 2021.09.3 output for five frozen drift rows."""

    patch = _RDKIT_2021_FEATURE_PATCHES.get(molecule_id)
    if patch is None:
        return graph
    if smiles != patch.smiles:
        raise ValueError("RDKit compatibility molecule identity mismatch")
    observed = raw_graph_record_sha256(molecule_id, graph)
    if observed == patch.official_sha256:
        return graph
    if observed != patch.modern_sha256:
        raise ValueError("RDKit compatibility input graph mismatch")
    if patch.member == "node":
        rows = [list(row) for row in graph.node_features]
        if rows[patch.item_index][patch.feature_index] != patch.modern_value:
            raise ValueError("RDKit compatibility node feature mismatch")
        rows[patch.item_index][patch.feature_index] = patch.official_value
        result = RawGraph(
            tuple(tuple(row) for row in rows),
            graph.directed_edges,
            graph.edge_features,
        )
    else:
        rows = [list(row) for row in graph.edge_features]
        # OGB stores each molecular bond in both directions.  The exact drift
        # pairs are adjacent in smiles2graph output.
        for index in (patch.item_index, patch.item_index + 1):
            if rows[index][patch.feature_index] != patch.modern_value:
                raise ValueError("RDKit compatibility edge feature mismatch")
            rows[index][patch.feature_index] = patch.official_value
        result = RawGraph(
            graph.node_features,
            graph.directed_edges,
            tuple(tuple(row) for row in rows),
        )
    if raw_graph_record_sha256(molecule_id, result) != patch.official_sha256:
        raise ValueError("RDKit compatibility output graph mismatch")
    return result


def floyd_warshall(
    adjacency: Sequence[Sequence[bool]],
) -> tuple[list[list[int]], list[list[int]]]:
    """Exact loop/tie behavior of the official Cython implementation."""

    size = len(adjacency)
    if size == 0 or any(len(row) != size for row in adjacency):
        raise ValueError("adjacency must be a non-empty square matrix")
    distance = [
        [
            0 if row == col else (1 if adjacency[row][col] else UNREACHABLE)
            for col in range(size)
        ]
        for row in range(size)
    ]
    path = [[-1 for _ in range(size)] for _ in range(size)]
    for middle in range(size):
        for source in range(size):
            source_middle = distance[source][middle]
            for target in range(size):
                candidate = source_middle + distance[middle][target]
                if distance[source][target] > candidate:
                    distance[source][target] = candidate
                    path[source][target] = middle
    for source in range(size):
        for target in range(size):
            if distance[source][target] >= UNREACHABLE:
                distance[source][target] = UNREACHABLE
                path[source][target] = UNREACHABLE
    return distance, path


def _intermediate_nodes(
    path: Sequence[Sequence[int]], source: int, target: int
) -> list[int]:
    middle = path[source][target]
    if middle == -1:
        return []
    return (
        _intermediate_nodes(path, source, middle)
        + [middle]
        + _intermediate_nodes(path, middle, target)
    )


def preprocess_raw_graph(graph: RawGraph, *, index: int = 0) -> ProcessedGraph:
    """Create every tensor consumed by the official Graphormer forward."""

    import torch

    node_count = len(graph.node_features)
    if not 1 <= node_count <= 128:
        raise ValueError("Graphormer molecule must contain 1..128 atoms")
    if len(graph.directed_edges) != len(graph.edge_features):
        raise ValueError("edge and edge-feature cardinality mismatch")
    x = torch.tensor(graph.node_features, dtype=torch.long)
    feature_offsets = 1 + torch.arange(x.shape[1], dtype=torch.long) * FEATURE_OFFSET
    x = x + feature_offsets
    adjacency = [[False for _ in range(node_count)] for _ in range(node_count)]
    attn_edge_type = torch.zeros((node_count, node_count, 3), dtype=torch.long)
    edge_offsets = 1 + torch.arange(3, dtype=torch.long) * FEATURE_OFFSET
    for (source, target), feature in zip(graph.directed_edges, graph.edge_features):
        if not 0 <= source < node_count or not 0 <= target < node_count:
            raise ValueError("edge endpoint is outside the molecule")
        if len(feature) != 3:
            raise ValueError("OGB bond feature width must be 3")
        adjacency[source][target] = True
        attn_edge_type[source, target] = torch.tensor(feature) + edge_offsets + 1
    spatial, path = floyd_warshall(adjacency)
    max_distance = max(max(row) for row in spatial)
    edge_input = torch.full(
        (node_count, node_count, max_distance, 3), -1, dtype=torch.long
    )
    for source in range(node_count):
        for target in range(node_count):
            if source == target or path[source][target] == UNREACHABLE:
                continue
            nodes = [source] + _intermediate_nodes(path, source, target) + [target]
            for step, (left, right) in enumerate(zip(nodes, nodes[1:])):
                edge_input[source, target, step] = attn_edge_type[left, right]
    degrees = torch.tensor(
        [sum(int(value) for value in row) for row in adjacency], dtype=torch.long
    )
    return ProcessedGraph(
        index=index,
        x=x,
        attn_bias=torch.zeros((node_count + 1, node_count + 1)),
        attn_edge_type=attn_edge_type,
        spatial_pos=torch.tensor(spatial, dtype=torch.long),
        in_degree=degrees,
        out_degree=degrees.clone(),
        edge_input=edge_input,
    )


def collate_graphs(
    graphs: Sequence[ProcessedGraph], *, multi_hop_max_dist: int = 5
) -> dict[str, Any]:
    """Direct Torch port of the official Graphormer collator."""

    import torch

    if not graphs:
        raise ValueError("at least one graph is required")
    max_nodes = max(graph.x.shape[0] for graph in graphs)
    # A valid single-atom/no-bond molecule has no shortest-path edge hops.
    # The embedding's padding id represents exactly that zero contribution,
    # while a literal zero-length hop axis later makes PyTorch's faithful
    # ``reshape(max_dist, -1, heads)`` ambiguous.  Keep one all-padding hop so
    # the model math remains a zero edge bias and the tensor ABI stays valid.
    max_dist = max(
        1,
        max(min(graph.edge_input.shape[2], multi_hop_max_dist) for graph in graphs),
    )

    def pad_1d(value: Any) -> Any:
        result = value.new_zeros((max_nodes,))
        result[: value.shape[0]] = value + 1
        return result

    def pad_x(value: Any) -> Any:
        result = value.new_zeros((max_nodes, value.shape[1]))
        result[: value.shape[0]] = value + 1
        return result

    def pad_bias(value: Any) -> Any:
        result = value.new_full((max_nodes + 1, max_nodes + 1), float("-inf"))
        result[: value.shape[0], : value.shape[1]] = value
        result[value.shape[0] :, : value.shape[1]] = 0
        return result

    def pad_edge_type(value: Any) -> Any:
        result = value.new_zeros((max_nodes, max_nodes, value.shape[2]))
        result[: value.shape[0], : value.shape[1]] = value
        return result

    def pad_spatial(value: Any) -> Any:
        result = value.new_zeros((max_nodes, max_nodes))
        result[: value.shape[0], : value.shape[1]] = value + 1
        return result

    def pad_edge_input(value: Any) -> Any:
        value = value[:, :, :multi_hop_max_dist]
        result = value.new_zeros((max_nodes, max_nodes, max_dist, value.shape[3]))
        result[: value.shape[0], : value.shape[1], : value.shape[2]] = value + 1
        return result

    biases = []
    for graph in graphs:
        bias = graph.attn_bias.clone()
        bias[1:, 1:][graph.spatial_pos >= 1024] = float("-inf")
        biases.append(pad_bias(bias))
    return {
        "idx": torch.tensor([graph.index for graph in graphs], dtype=torch.long),
        "attn_bias": torch.stack(biases),
        "attn_edge_type": torch.stack(
            [pad_edge_type(graph.attn_edge_type) for graph in graphs]
        ),
        "spatial_pos": torch.stack(
            [pad_spatial(graph.spatial_pos) for graph in graphs]
        ),
        "in_degree": torch.stack([pad_1d(graph.in_degree) for graph in graphs]),
        "out_degree": torch.stack([pad_1d(graph.out_degree) for graph in graphs]),
        "x": torch.stack([pad_x(graph.x) for graph in graphs]),
        "edge_input": torch.stack(
            [pad_edge_input(graph.edge_input) for graph in graphs]
        ),
    }
