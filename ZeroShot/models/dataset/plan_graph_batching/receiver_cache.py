"""Opt-in CPU topology cache; cached indices never depend on message values."""
import os
from dataclasses import dataclass

import torch


ATTRIBUTE = '_zeroshot_receiver_cache'


def receiver_cache_enabled():
    value = os.environ.get('ZEROSHOT_RECEIVER_CACHE', '0')
    if value not in ('0', '1'):
        raise ValueError('ZEROSHOT_RECEIVER_CACHE must be 0 or 1')
    return value == '1'


@dataclass(frozen=True)
class ReceiverCache:
    graph_index: object
    node_counts: dict
    indices: dict


def pass_key(etypes, destination):
    return tuple(sorted(tuple(edge) for edge in etypes)), destination


def build_receiver_cache(graph):
    """Called once after CPU collation, before graph transfer.

    Cache complete edge-name passes and edge-name/destination passes, exactly the
    forms used by ZeroShotModel.PassDirection. Other/custom selections fall back.
    DGL's graph-index identity invalidates entries after public topology mutations.
    """
    if not receiver_cache_enabled():
        return
    if graph.device.type != 'cpu':
        raise ValueError('Receiver cache must be built before moving the CPU graph')
    edges = [tuple(edge) for edge in graph.canonical_etypes]
    groups = set()
    for name in {edge[1] for edge in edges}:
        selected = tuple(sorted(edge for edge in edges if edge[1] == name))
        groups.add(selected)
        for dest in {edge[2] for edge in selected}:
            groups.add(tuple(edge for edge in selected if edge[2] == dest))
    by_name_destination = {}
    node_counts = {name: graph.num_nodes(name) for name in graph.ntypes}
    cached = {}
    for selected in groups:
        for dest in {edge[2] for edge in selected}:
            local_key = selected[0][1], dest
            if local_key not in by_name_destination:
                mask = torch.zeros(node_counts[dest], dtype=torch.bool)
                for edge in selected:
                    if edge[2] == dest:
                        mask |= graph.in_degrees(etype=edge) > 0
                by_name_destination[local_key] = mask.nonzero(as_tuple=False).flatten()
            cached[pass_key(selected, dest)] = by_name_destination[local_key]
    setattr(graph, ATTRIBUTE, ReceiverCache(graph._graph, node_counts, cached))


def move_receiver_cache(source, target):
    """DGL.to shallow-copies Python attributes, so move cached tensors explicitly."""
    cache = getattr(source, ATTRIBUTE, None)
    if (not receiver_cache_enabled() or not isinstance(cache, ReceiverCache)
            or cache.graph_index is not source._graph):
        if hasattr(target, ATTRIBUTE):
            delattr(target, ATTRIBUTE)
        return
    # Multiple pass keys may share the same receiver tensor; transfer each once.
    transferred = {}
    indices = {}
    for key, tensor in cache.indices.items():
        if id(tensor) not in transferred:
            transferred[id(tensor)] = tensor.to(target.device)
        indices[key] = transferred[id(tensor)]
    setattr(target, ATTRIBUTE, ReceiverCache(target._graph, cache.node_counts, indices))


def get_receiver_indices(graph, etypes, destination, rows, device):
    """Return None for disabled, absent, stale or nonmatching cache (no GPU sync)."""
    if not receiver_cache_enabled():
        return None
    cache = getattr(graph, ATTRIBUTE, None)
    if not isinstance(cache, ReceiverCache) or cache.graph_index is not getattr(graph, '_graph', None):
        return None
    if cache.node_counts.get(destination) != rows:
        return None
    indices = cache.indices.get(pass_key(etypes, destination))
    if (indices is None or indices.dtype != torch.long or indices.ndim != 1
            or indices.device != device):
        return None
    return indices
