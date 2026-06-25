from typing import List, Dict, Optional, Literal, Any, Union
import uuid
from dataclasses import dataclass, field

OpType = Literal["ADD", "UPDATE", "DELETE", "LINK", "SUMMARIZE"]

class Node:
    def __init__(self, id: Optional[str], content: str, timestamp: Optional[int], created_by_op_id: Optional[str], neighborhood: Optional[Dict] = None):
        self.id = id
        self.content = content
        self.timestamp = timestamp
        self.neighborhood = neighborhood
        self.created_by_op_id = created_by_op_id

# A graph is represented by the nodes that it connects and the operation that created it
# The operations will be important so that RL will know which operations produced good and bad edges
class Edge:
    def __init__(self, id: Optional[str], source: Optional[str], target: Optional[str], timestamp: Optional[int]):
        self.id = id
        self.timestamp = timestamp
        self.source = source
        self.target = target
@dataclass
class Operation:
    
    type: OpType
    target_ids = List[str] = field(default_factory=list)
    content: Optional[str] = None
    relation: Optional[str] = None
    timestamp = Optional[int] = None # turn index
    id: Optional[str] = None

    added: List[str] = field(default_factory=list)
    removed: List[str] = field(dfault_factory=list)
    success: bool = True
    failure_reason: Optional[str] = None

    reward: Optional[float] = None

    def __post_init__(self):
        if self.id is None:
            self.id = f"o_{uuid.uuid4().hex[:8]}"


# A graph is classified by its nodes and edges
class MemoryGraph:
    def __init__(self, nodes: Optional[Dict] = {}, edges: Optional[Dict] = None):
        self.nodes = nodes
        self.edges = edges

    def _new_id(self, prefix):
        return f"{prefix}_{uuid.uuid4().hex[:8]}"

    def _add_node(self, content, timestamp, op_id):
        node_id = self._new_id("n")
        self.nodes[node_id] = Node(id=node_id, content=content, timstamp=timestamp)
        self.nodes[node_id].created_by_op_id = op_id
        return node_id
    
    def _add_edge(self, source, target, timestamp, op_id):
        edge_id = self._new_id("e")
        self.edges[edge_id] = Edge(id=edge_id, source=source, target=target, timestamp=timestamp, created_by_op_id=op_id)
        return edge_id
    
    def _remove_edge(self, edge_id):
        self.edges.pop(edge_id, None)
        return edge_id
    
    # Deleting a node deletes its incident edges
    def _remove_node(self, node_id):
        incident = [e for e, edge in self.edges.items() if edge.source ==node_id or edge.target ==node_id]

        for e in incident:
            self._remove_edge(e)
        self.nodes.pop(node_id, None)
        return node_id, incident
    
    def apply_operation(self, op: Operation):

        if op.type == "ADD":
            self._add_node(op.content, op.timestamp, op)

    



