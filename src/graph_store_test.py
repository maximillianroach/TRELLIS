# Run with python test_memory_graph.py

# Tests basic functionality of graph_store, no LLM calls yet

from graph_store import MemoryGraph, Operation
import os
import tempfile

def make_add(content, timestamp=0):
    return Operation(type="ADD", content=content, timestamp=timestamp)

def test_add_creates_node_records_outcome():
    g = MemoryGraph()
    op = make_add("Jolene moved to Portugal")
    g.apply_operation(op)

    assert op.success
    assert len(op.added) == 1
    node_id = op.added[0]
    assert node_id in g.nodes
    assert g.get_node(node_id).content == "Jolene moved to Portugal"

    assert op.id in g.operations
    assert g.get_node(node_id).updated_by_ops == [op.id]

def test_link_creates_edge_and_neighborhood_reflects_it():
    g = MemoryGraph()
    a = make_add("A"); g.apply_operation(a)
    b = make_add("B"); g.apply_operation(b)
    na, nb = a.added[0], b.added[0]

    link = Operation(type="LINK", target_ids = [na,nb], relation="TEMPORAL_NEXT")
    g.apply_operation(link)

    assert link.success
    assert len(link.added) == 1
    edge_id = link.added[0]
    assert g.get_edge(edge_id).relation == "TEMPORAL_NEXT"

    assert nb in g.extract_neighborhood(na)
    assert na in g.extract_neighborhood(nb)

def test_update_changes_content_and_stamps_op():
    g = MemoryGraph()
    a = make_add("old occupation"); g.apply_operation(a)
    nid = a.added[0]

    up = Operation(type="UPDATE", target_ids=[nid], content="new occupation")
    g.apply_operation(up)

    assert up.success
    assert g.get_node(nid).content == "new occupation"
    assert up.id in g.get_node(nid).updated_by_ops
    assert up.added == [] and up.removed == []

def test_delete_cascades_to_inciden_edges_and_records_footprint():
    g = MemoryGraph()
    a = make_add("A"); g.apply_operation(a)
    b = make_add("B"); g.apply_operation(b)
    na, nb = a.added[0], b.added[0]
    link = Operation(type="LINK", target_ids=[na,nb], relation="CAUSES")

    g.apply_operation(link)
    edge_id = link.added[0]
 
    dele = Operation(type="DELETE", target_ids=[na])
    g.apply_operation(dele)
 
    assert dele.success
    assert na not in g.nodes                          
    assert edge_id not in g.edges                     
    assert na in dele.removed                          
    assert edge_id in dele.removed                     
    assert g.extract_neighborhood(na) == {}

def test_invalid_ops_are_recorded_as_failures_not_crashes():
    g = MemoryGraph()
 
    up = Operation(type="UPDATE", target_ids=["n_missing"], content="x")
    g.apply_operation(up)                              
    assert up.success is False
    assert up.failure_reason is not None
    assert up.id in g.operations                       
 
    dele = Operation(type="DELETE", target_ids=["n_missing"])
    g.apply_operation(dele)
    assert dele.success is False
 
    link = Operation(type="LINK", target_ids=["n_missing", "n_also_missing"],
                     relation="ELABORATES")
    g.apply_operation(link)
    assert link.success is False
    assert len(g.edges) == 0   

def test_operation_log_captures_everything():
    g = MemoryGraph()
    ops = [make_add("one"), make_add("two")]
    for op in ops:
        g.apply_operation(op)

    for op in ops:
        logged = g.operations[op.id]
        assert logged is op
        assert logged.type == "ADD"
        assert len(logged.added) == 1  
    
# Persistance test, save/load
def build_nontrivial_graph() -> MemoryGraph:
    g = MemoryGraph()
 
    # a few ADDs (one with real metadata so keywords/tags/embedding round-trip)
    a = Operation(type="ADD", content="Jolene moved to Portugal", timestamp=1,
                  keywords=["Jolene", "Portugal"], tags=["relocation"],
                  embedding=[0.1, 0.2, 0.3])
    g.apply_operation(a)
    b = Operation(type="ADD", content="Jolene works as a data scientist", timestamp=2)
    g.apply_operation(b)
    c = Operation(type="ADD", content="temporary node", timestamp=3)
    g.apply_operation(c)
 
    na, nb, nc = a.added[0], b.added[0], c.added[0]
 
    # a LINK (edge with a relation)
    link = Operation(type="LINK", target_ids=[na, nb], relation="SAME_ENTITY", timestamp=2)
    g.apply_operation(link)
 
    # an UPDATE (adds a second entry to the node's updated_by_ops)
    up = Operation(type="UPDATE", target_ids=[nb], content="Jolene is a senior data scientist")
    g.apply_operation(up)
 
    # a DELETE that cascades (nc had no edges here, but exercise the path)
    link2 = Operation(type="LINK", target_ids=[na, nc], relation="TEMPORAL_NEXT")
    g.apply_operation(link2)
    dele = Operation(type="DELETE", target_ids=[nc])
    g.apply_operation(dele)   # removes nc AND the link2 edge
 
    # a FAILED op -- must persist as a failure, not vanish
    bad = Operation(type="UPDATE", target_ids=["n_does_not_exist"], content="x")
    g.apply_operation(bad)
 
    # a reward written onto an op (as RL would)
    a.reward = 0.75
 
    return g

def assert_graphs_equal(g1: MemoryGraph, g2: MemoryGraph):
    # same node set + fields
    assert g1.nodes.keys() == g2.nodes.keys(), "node ids differ"
    for nid in g1.nodes:
        n1, n2 = g1.nodes[nid], g2.nodes[nid]
        assert n1.content == n2.content
        assert n1.timestamp == n2.timestamp
        assert n1.keywords == n2.keywords
        assert n1.tags == n2.tags
        assert n1.embedding == n2.embedding
        assert n1.updated_by_ops == n2.updated_by_ops, f"updated_by_ops differ for {nid}"
 
    # same edge set + fields
    assert g1.edges.keys() == g2.edges.keys(), "edge ids differ"
    for eid in g1.edges:
        e1, e2 = g1.edges[eid], g2.edges[eid]
        assert (e1.source, e1.target, e1.relation, e1.timestamp) == \
               (e2.source, e2.target, e2.relation, e2.timestamp)
 
    # same operations log + OUTCOME fields (the important part)
    assert g1.operations.keys() == g2.operations.keys(), "operation ids differ"
    for oid in g1.operations:
        o1, o2 = g1.operations[oid], g2.operations[oid]
        assert o1.type == o2.type
        assert o1.target_ids == o2.target_ids
        assert o1.added == o2.added, f"added differs for {oid}"
        assert o1.removed == o2.removed, f"removed differs for {oid}"
        assert o1.success == o2.success, f"success differs for {oid}"
        assert o1.failure_reason == o2.failure_reason
        assert o1.reward == o2.reward, f"reward differs for {oid}"
    
def test_round_trip_equality():
    g = build_nontrivial_graph()
 
    path = os.path.join(tempfile.gettempdir(), "graph_round_trip.json")
    g.save(path)
    g2 = MemoryGraph.load(path)
 
    assert_graphs_equal(g, g2)
 
    # spot-check the things most likely to silently break:
    # 1. a failed op survived as a failure
    failed = [o for o in g2.operations.values() if not o.success]
    assert len(failed) == 1 and failed[0].failure_reason is not None
 
    # 2. the reward survived
    rewarded = [o for o in g2.operations.values() if o.reward is not None]
    assert len(rewarded) == 1 and rewarded[0].reward == 0.75
 
    # 3. an UPDATE left two ops on the node's history
    multi = [n for n in g2.nodes.values() if len(n.updated_by_ops) == 2]
    assert len(multi) == 1
 
    # 4. loaded objects behave like live ones (neighborhood still works)
    for nid in g2.nodes:
        _ = g2.extract_neighborhood(nid)   # must not raise


ALL_TESTS = [
    test_add_creates_node_records_outcome,
    test_link_creates_edge_and_neighborhood_reflects_it,
    test_update_changes_content_and_stamps_op,
    test_delete_cascades_to_inciden_edges_and_records_footprint,
    test_invalid_ops_are_recorded_as_failures_not_crashes,
    test_operation_log_captures_everything,
    test_round_trip_equality
]

if __name__ == "__main__":
    for t in ALL_TESTS:
        t()
        print(f"PASS: {t.__name__}")
    print(f"\nAll {len(ALL_TESTS)} tests passed.")