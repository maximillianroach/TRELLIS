from typing import List, Dict, Optional, Literal, Any, Union

class Node:
    def __init__(self, id: Optional[str], content: str, timestamp: Optional[str], neighborhood: Optional[Dict] = {}):
        self.id = id
        self.content = content
        self.timestamp = timestamp
        self.neighborhood = neighborhood

# A graph is represented by the nodes that it connects and the operation that created it
# The operation will be important so that RL will know which operations produced good and bad edges
class Edge:
    def __init__(self, id: Optional[str], timestamp: Optional[str], nodes: Optional[List] = {}):
        self.id = id
        self.timestamp = timestamp
        self.nodes = nodes

# A graph is classified by its nodes and edges
class MemoryGraph:
    def __init__(self, nodes: Optional[Dict] = {}, edges: Optional[Dict] = {}):
        self.nodes = nodes
        self.edges = edges

