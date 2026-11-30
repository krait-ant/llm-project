"""Сборка графа знаний из результатов извлечения. Требование FR-2."""

import networkx as nx

from assistant.infra.schemas import ExtractionResult


def build_graph(results: list[ExtractionResult]) -> nx.DiGraph:
    """Объединяет результаты по всем чанкам в один направленный граф.

    Узел: идентификатор `Entity.node_id`, атрибуты `type`, `name`, `sources` (список chunk_id).
    Ребро: атрибуты `type`, `weight` (число разных чанков, где связь найдена), `sources`.
    Связи, не соответствующие схеме (`Relation.matches_schema`), отбрасываются. Если между двумя
    деталями есть `REPLACED_BY` в обе стороны, остаётся связь с большим весом, при равенстве
    отбрасываются обе. Число таких конфликтов записывается в `graph.graph["conflicts"]`.
    """
    # TODO: узлы, рёбра с весами, проверка схемы, разбор встречных замен
    graph = nx.DiGraph()

    for result in results:
        chunk_id = result.chunk_id

        for entity in result.entities:
            if not graph.has_node(entity.node_id):
                graph.add_node(
                    entity.node_id,
                    type=entity.type,
                    name=entity.name,
                    sources=[],
                )

            sources = graph.nodes[entity.node_id]["sources"]
            if chunk_id not in sources:
                sources.append(chunk_id)

        for relation in result.relations:
            if not relation.matches_schema():
                continue

            source_id = relation.subject.node_id
            target_id = relation.object.node_id

            if source_id not in graph or target_id not in graph:
                continue

            if not graph.has_edge(source_id, target_id):
                graph.add_edge(
                    source_id,
                    target_id,
                    type=relation.type,
                    weight=0,
                    sources=[],
                )

            edge = graph[source_id][target_id]

            if edge["type"] != relation.type:
                raise ValueError(
                    f"Несколько типов связей между узлами "
                    f"{source_id!r} -> {target_id!r}: "
                    f"{edge['type']!r} и {relation.type!r}"
                )

            if chunk_id not in edge["sources"]:
                edge["sources"].append(chunk_id)
                edge["weight"] = len(edge["sources"])

    conflicts = 0
    processed_pairs = set()

    for source_id, target_id in list(graph.edges):
        if source_id == target_id:
            continue

        pair = frozenset((source_id, target_id))
        if pair in processed_pairs:
            continue
        processed_pairs.add(pair)

        forward = graph.get_edge_data(source_id, target_id)
        backward = graph.get_edge_data(target_id, source_id)

        if (
                forward is None
                or backward is None
                or forward["type"] != "REPLACED_BY"
                or backward["type"] != "REPLACED_BY"
        ):
            continue

        conflicts += 1

        if forward["weight"] > backward["weight"]:
            graph.remove_edge(target_id, source_id)
        elif forward["weight"] < backward["weight"]:
            graph.remove_edge(source_id, target_id)
        else:
            graph.remove_edge(source_id, target_id)
            graph.remove_edge(target_id, source_id)

    graph.graph["conflicts"] = conflicts

    return graph