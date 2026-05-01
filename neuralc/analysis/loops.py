"""
Advanced CFG analysis: dominator trees, edge classification, loop detection, dataflow features.
"""

import re
from collections import defaultdict


def _build_adjacency(blocks, edges):
    """Build adjacency lists and label sets from blocks and edges."""
    labels = [b["label"] for b in blocks]
    succs = defaultdict(list)
    preds = defaultdict(list)
    for src, dst in edges:
        succs[src].append(dst)
        preds[dst].append(src)
    return labels, succs, preds


def compute_dominators(blocks, edges):
    """
    Compute immediate dominators using iterative dataflow algorithm.

    Returns:
        idom: dict mapping each block label to its immediate dominator
              (entry block maps to None)
    """
    if not blocks:
        return {}

    labels, succs, preds = _build_adjacency(blocks, edges)
    entry = labels[0]
    label_set = set(labels)

    # Initialize dominator sets
    dom = {}
    dom[entry] = {entry}
    for label in labels:
        if label != entry:
            dom[label] = set(label_set)

    # Iterate until fixed point
    changed = True
    while changed:
        changed = False
        for label in labels:
            if label == entry:
                continue
            pred_labels = preds[label]
            if not pred_labels:
                new_dom = {label}
            else:
                new_dom = set.intersection(*(dom[p] for p in pred_labels if p in dom))
                new_dom = new_dom | {label}
            if new_dom != dom[label]:
                dom[label] = new_dom
                changed = True

    # Extract immediate dominators from dominator sets
    idom = {entry: None}
    for label in labels:
        if label == entry:
            continue
        # idom(n) = the dominator of n (other than n itself) that is dominated
        # by all other dominators of n
        strict_doms = dom[label] - {label}
        if not strict_doms:
            idom[label] = None
            continue
        # idom is the strict dominator with the largest dominator set
        # (closest to n in the dominator tree)
        idom_candidate = max(strict_doms, key=lambda d: len(dom[d]))
        idom[label] = idom_candidate

    return idom


def _dominates(a, b, idom):
    """Check if block a dominates block b."""
    current = b
    visited = set()
    while current is not None:
        if current == a:
            return True
        if current in visited:
            break
        visited.add(current)
        current = idom.get(current)
    return False


def classify_edges(blocks, edges, idom):
    """
    Classify CFG edges using DFS into: tree, forward, back, cross.

    Returns:
        list of (src, dst, edge_type) where edge_type is one of
        'tree', 'forward', 'back', 'cross'
    """
    labels, succs, preds = _build_adjacency(blocks, edges)
    if not labels:
        return []

    entry = labels[0]

    WHITE, GRAY, BLACK = 0, 1, 2
    color = {label: WHITE for label in labels}
    discover = {}
    finish = {}
    time_counter = 0
    tree_edges = set()

    def dfs_iterative(start):
        nonlocal time_counter
        # Stack contains (node, iterator_over_successors, is_entering)
        time_counter += 1
        discover[start] = time_counter
        color[start] = GRAY
        stack = [(start, iter(succs[start]))]

        while stack:
            u, children = stack[-1]
            try:
                v = next(children)
                if v not in color:
                    continue
                if color[v] == WHITE:
                    tree_edges.add((u, v))
                    color[v] = GRAY
                    time_counter += 1
                    discover[v] = time_counter
                    stack.append((v, iter(succs[v])))
            except StopIteration:
                stack.pop()
                color[u] = BLACK
                time_counter += 1
                finish[u] = time_counter

    dfs_iterative(entry)
    # Handle unreachable nodes
    for label in labels:
        if color[label] == WHITE:
            dfs_iterative(label)

    classified = []
    for src, dst in edges:
        if src not in discover or dst not in discover:
            classified.append((src, dst, "cross"))
            continue

        if (src, dst) in tree_edges:
            classified.append((src, dst, "tree"))
        elif discover[dst] <= discover[src] and finish[src] <= finish[dst]:
            # dst is ancestor of src -> back edge
            classified.append((src, dst, "back"))
        elif discover[src] <= discover[dst] and finish[dst] <= finish[src]:
            # dst is descendant of src -> forward edge
            classified.append((src, dst, "forward"))
        else:
            classified.append((src, dst, "cross"))

    return classified


def detect_loops(blocks, edges, idom, edge_classes):
    """
    Detect natural loops from back edges.

    A natural loop for back edge (src -> header) is the set of blocks
    that can reach src without going through header, plus header.

    Returns:
        list of dicts: {header, body, depth, n_exits, body_size}
    """
    labels, succs, preds = _build_adjacency(blocks, edges)
    block_map = {b["label"]: b for b in blocks}

    # Find back edges where header dominates src
    back_edges = []
    for src, dst, etype in edge_classes:
        if etype == "back" and _dominates(dst, src, idom):
            back_edges.append((src, dst))

    loops = []
    for tail, header in back_edges:
        # Collect loop body via reverse BFS from tail
        body = {header}
        worklist = [tail]
        while worklist:
            node = worklist.pop()
            if node in body:
                continue
            body.add(node)
            for p in preds[node]:
                if p not in body:
                    worklist.append(p)

        # Count exits: edges from body to outside body
        n_exits = 0
        for label in body:
            for s in succs[label]:
                if s not in body:
                    n_exits += 1

        # Body size: total instructions
        body_size = sum(len(block_map[l]["instructions"]) for l in body if l in block_map)

        loops.append({
            "header": header,
            "body": sorted(body),
            "depth": 0,  # computed below
            "n_exits": n_exits,
            "body_size": body_size,
        })

    # Compute loop depths by nesting
    for i, loop_a in enumerate(loops):
        for j, loop_b in enumerate(loops):
            if i == j:
                continue
            # If loop_a's header is inside loop_b's body, loop_a is nested
            if loop_a["header"] in loop_b["body"] and set(loop_a["body"]).issubset(set(loop_b["body"])):
                loops[i]["depth"] += 1

    return loops


def compute_dataflow_features(block):
    """
    Compute lightweight dataflow features for a basic block.

    Returns:
        dict with n_defs, n_uses, n_live_in_estimate
    """
    instrs = block["instructions"]
    defined = set()
    used_before_def = set()

    var_pattern = re.compile(r'%([a-zA-Z0-9_.]+)')

    for instr in instrs:
        # Find uses (right-hand side of =, or all %vars in non-assignment instrs)
        if '=' in instr:
            parts = instr.split('=', 1)
            lhs = parts[0].strip()
            rhs = parts[1]

            # Uses on RHS
            for match in var_pattern.finditer(rhs):
                var = match.group(1)
                if var not in defined:
                    used_before_def.add(var)

            # Definition on LHS
            for match in var_pattern.finditer(lhs):
                defined.add(match.group(1))
        else:
            # Non-assignment: all %vars are uses
            for match in var_pattern.finditer(instr):
                var = match.group(1)
                if var not in defined:
                    used_before_def.add(var)

    return {
        "n_defs": len(defined),
        "n_uses": sum(len(var_pattern.findall(i)) for i in instrs),
        "n_live_in_estimate": len(used_before_def),
    }
