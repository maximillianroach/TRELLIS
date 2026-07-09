from typing import List, Dict, Optional, Literal
import uuid
import json
from dataclasses import dataclass, field, asdict

'''
GENERAL STRUCTURE

* The memory graph is a set of nodes and edges.
* Every mutation flows through a single Operation object and a single
  chokepoint (apply_operation) so that:
    - the operation log records BOTH intent (type/target_ids/content/relation)
      and outcome (added/removed/success/failure_reason);
    - RL (Phase 8) can later attach a reward to each operation and trace which
      nodes/edges it produced via `added` / `removed`.
* Neighborhood is COMPUTED from the edge set (single source of truth), never
  cached on the node.
'''

OpType = Literal["ADD", "UPDATE", "DELETE", "LINK"]
EdgeRelations = Literal["ELABORATES", "CONTRADICTS", "SAME_ENTITY", "TEMPORAL_NEXT", "CAUSES"]


class Node:
    def __init__(self, id: Optional[str], content: str, timestamp: Optional[int],
                 keywords: Optional[List[str]], tags: Optional[List[str]],
                 embedding: Optional[List[float]], created_by_op_id: Optional[str]):
        self.id = id
        self.content = content
        self.timestamp = timestamp
        self.keywords = keywords
        self.tags = tags
        self.embedding = embedding
        # ops that have touched this node (creation + any later UPDATE)
        self.updated_by_ops = [created_by_op_id]


class Edge:
    def __init__(self, id: Optional[str], source: Optional[str], created_by_op_id: Optional[str],
                 target: Optional[str], relation: Optional[EdgeRelations], timestamp: Optional[int]):
        self.id = id
        self.timestamp = timestamp
        self.source = source
        self.target = target
        self.relation = relation
        self.updated_by_ops = [created_by_op_id]


@dataclass
class Operation:
    type: OpType
    # --- intent: set where the decision is made -------------------------------
    target_ids: List[str] = field(default_factory=list)
    content: Optional[str] = None
    keywords: Optional[List[str]] = None
    tags: Optional[List[str]] = None
    embedding: Optional[List[float]] = None
    timestamp: Optional[int] = None      # turn index
    relation: Optional[str] = None       # for LINK
    id: Optional[str] = None
    creation_reason: Optional[str] = None

    # --- outcome: filled by apply_operation ----------------------------------
    added: List[str] = field(default_factory=list)     # ids this op created
    removed: List[str] = field(default_factory=list)   # ids this op destroyed
    success: bool = True
    failure_reason: Optional[str] = None

    # --- set in the RL phase --------------------------------------------------
    reward: Optional[float] = None

    def __post_init__(self):
        if self.id is None:
            self.id = f"o_{uuid.uuid4().hex[:8]}"


class MemoryGraph:
    def __init__(self, nodes: Optional[Dict] = None, edges: Optional[Dict] = None):
        self.nodes = nodes if nodes else {}
        self.edges = edges if edges else {}
        self.operations: Dict[str, Operation] = {}

    def _new_id(self, prefix: str) -> str:
        return f"{prefix}_{uuid.uuid4().hex[:8]}"

    # --- raw mutators: only touch the dicts, return what changed --------------
    def _add_node(self, content, timestamp, keywords, tags, embedding, op_id) -> str:
        node_id = self._new_id("n")
        self.nodes[node_id] = Node(
            id=node_id, content=content, timestamp=timestamp,
            keywords=keywords, tags=tags, embedding=embedding, created_by_op_id=op_id,
        )
        return node_id

    def _add_edge(self, source, target, timestamp, relation, op_id) -> str:
        edge_id = self._new_id("e")
        self.edges[edge_id] = Edge(
            id=edge_id, source=source, target=target,
            relation=relation, timestamp=timestamp, created_by_op_id=op_id,
        )
        return edge_id

    def _remove_edge(self, edge_id) -> str:
        self.edges.pop(edge_id, None)
        return edge_id

    def _remove_node(self, node_id):
        # deleting a node cascades to its incident edges
        incident = [e for e, edge in self.edges.items()
                    if edge.source == node_id or edge.target == node_id]
        for e in incident:
            self._remove_edge(e)
        self.nodes.pop(node_id, None)
        return node_id, incident

    # --- the single chokepoint: mutate + record outcome ----------------------
    def apply_operation(self, op: Operation) -> Operation:
        # log up front so even failed ops are recorded exactly once
        self.operations[op.id] = op

        if op.type == "ADD":
            node_id = self._add_node(op.content, op.timestamp, op.keywords,
                                     op.tags, op.embedding, op.id)
            op.added.append(node_id)

        elif op.type == "UPDATE":
            node_id = op.target_ids[0] if op.target_ids else None
            node = self.get_node(node_id)
            if node is None:
                op.success = False
                op.failure_reason = f"UPDATE target {node_id} not found"
                return op
            node.content = op.content
            node.updated_by_ops.append(op.id)   # UPDATE adds/removes nothing

        elif op.type == "DELETE":
            node_id = op.target_ids[0] if op.target_ids else None
            if self.get_node(node_id) is None:
                op.success = False
                op.failure_reason = f"DELETE target {node_id} not found"
                return op
            removed_node, incident = self._remove_node(node_id)
            op.removed = [removed_node] + incident   # record the full cascade

        elif op.type == "LINK":
            if len(op.target_ids) != 2:
                op.success = False
                op.failure_reason = f"LINK expects 2 target_ids, got {op.target_ids}"
                return op
            source, target = op.target_ids
            if self.get_node(source) is None or self.get_node(target) is None:
                op.success = False
                op.failure_reason = f"LINK endpoint missing: {source} / {target}"
                return op
            edge_id = self._add_edge(source=source, target=target,
                                     relation=op.relation, timestamp=op.timestamp, op_id=op.id)
            op.added.append(edge_id)

        else:
            op.success = False
            op.failure_reason = f"Unknown op type {op.type}"

        return op

    # --- reads ---------------------------------------------------------------
    def get_node(self, node_id: Optional[str]) -> Optional[Node]:
        return self.nodes.get(node_id) if node_id is not None else None

    def get_edge(self, edge_id: Optional[str]) -> Optional[Edge]:
        return self.edges.get(edge_id) if edge_id is not None else None

    # --- persistence ---------------------------------------------------------
    # Everything references everything else by id (edges hold source/target ids,
    # ops hold added/removed ids), so there are no object pointers to untangle --
    # serialization is just "turn each object into its field dict".
    #
    # NOTE: embeddings are inlined here. Fine at this scale; if graphs get large,
    # move embeddings to the vector index and drop them from this file.
    # NOTE: assumes embeddings are plain lists of floats (JSON-native). If you
    # ever store numpy arrays, convert to .tolist() before saving.
    def to_dict(self) -> Dict:
        return {
            "version": 1,
            # vars(obj) is exactly the instance's stored attributes
            "nodes": {nid: vars(n) for nid, n in self.nodes.items()},
            "edges": {eid: vars(e) for eid, e in self.edges.items()},
            # Operation is a dataclass -> asdict gives every field incl. outcome + reward
            "operations": {oid: asdict(op) for oid, op in self.operations.items()},
        }

    def save(self, path: str) -> None:
        with open(path, "w") as f:
            json.dump(self.to_dict(), f, indent=2)

    @classmethod
    def from_dict(cls, data: Dict) -> "MemoryGraph":
        g = cls()
        # Reconstruct objects DIRECTLY -- do NOT route through apply_operation,
        # which would mint new ids and double the log. We're restoring finished
        # state, not re-applying history.
        for nid, nd in data.get("nodes", {}).items():
            node = Node.__new__(Node)          # bypass __init__
            node.__dict__.update(nd)           # restore stored attributes verbatim
            g.nodes[nid] = node
        for eid, ed in data.get("edges", {}).items():
            edge = Edge.__new__(Edge)
            edge.__dict__.update(ed)
            g.edges[eid] = edge
        for oid, od in data.get("operations", {}).items():
            g.operations[oid] = Operation(**od)  # dataclass takes all fields; id present so __post_init__ is a no-op
        return g

    @classmethod
    def load(cls, path: str) -> "MemoryGraph":
        with open(path) as f:
            return cls.from_dict(json.load(f))

    def extract_neighborhood(self, node_id: str) -> Dict[str, Node]:
        # computed from the edge set; always returns a dict
        if not self.get_node(node_id):
            return {}
        neighborhood: Dict[str, Node] = {}
        for edge_id in self.edges:
            edge = self.get_edge(edge_id)
            if edge.source == node_id:
                neighborhood[edge.target] = self.get_node(edge.target)
            if edge.target == node_id:
                neighborhood[edge.source] = self.get_node(edge.source)
        return neighborhood