import json
import re
from collections import defaultdict

from neuralc.analysis.loops import (
    compute_dominators,
    classify_edges,
    detect_loops,
    compute_dataflow_features,
)


def extract_basic_blocks(ir_file):
    """
    Extract basic blocks from LLVM IR.
    Handles both symbolic labels (entry, for.body, if.then) and numeric labels.
    Captures the implicit entry block after 'define'.
    Tracks function boundaries with function_id per block.
    """

    blocks = []
    current_block = None
    in_function = False
    function_id = -1
    function_name = None

    define_pattern = re.compile(r'^define\s.*@(\w+)\s*\(')
    label_pattern = re.compile(r'^([a-zA-Z_.][a-zA-Z0-9_.]*|\d+):\s*(;.*)?$')

    with open(ir_file) as f:
        for line in f:
            stripped = line.strip()

            # Detect function start — create implicit entry block
            if stripped.startswith('define '):
                if current_block:
                    blocks.append(current_block)
                    current_block = None
                in_function = True
                function_id += 1

                # Extract function name
                match = define_pattern.match(stripped)
                function_name = match.group(1) if match else f"func_{function_id}"

                current_block = {
                    "label": f"{function_name}.entry" if function_id > 0 else "entry",
                    "instructions": [],
                    "function_id": function_id,
                    "function_name": function_name,
                }
                continue

            # Detect function end
            if stripped == '}' and in_function:
                if current_block:
                    blocks.append(current_block)
                    current_block = None
                in_function = False
                continue

            if not in_function:
                continue

            # Skip metadata, attributes, empty lines, comments
            if not stripped or stripped.startswith(';') or stripped.startswith('!') \
                    or stripped.startswith('declare') or stripped.startswith('attributes'):
                continue

            # Check for label
            match = label_pattern.match(stripped)
            if match:
                if current_block:
                    blocks.append(current_block)
                current_block = {
                    "label": match.group(1),
                    "instructions": [],
                    "function_id": function_id,
                    "function_name": function_name,
                }
                continue

            # Accumulate instructions
            if current_block:
                current_block["instructions"].append(stripped)

    if current_block:
        blocks.append(current_block)

    return blocks


def extract_edges(blocks):
    """
    Extract control flow edges from branch/switch instructions.
    Also extracts inter-function call edges.
    """

    edges = []
    call_edges = []

    # Build a set of known function entry labels
    func_entries = {}  # function_name -> entry block label
    for block in blocks:
        fname = block.get("function_name", "")
        if fname and fname not in func_entries:
            func_entries[fname] = block["label"]

    for block in blocks:
        src = block["label"]

        for instr in block["instructions"]:
            # Control flow edges
            if "label %" in instr:
                parts = instr.split("label %")
                for p in parts[1:]:
                    dst = p.split()[0].replace(",", "").replace(")", "")
                    edges.append((src, dst))

            # Call edges (inter-function)
            if "call " in instr or "invoke " in instr:
                # Extract called function name: @function_name(
                call_match = re.search(r'@(\w+)\s*\(', instr)
                if call_match:
                    callee = call_match.group(1)
                    if callee in func_entries:
                        call_edges.append((src, func_entries[callee], callee))

    return edges


ARITHMETIC_OPS = {
    'add', 'sub', 'mul', 'sdiv', 'udiv', 'srem', 'urem',
    'fadd', 'fsub', 'fmul', 'fdiv', 'frem'
}
MEMORY_OPS = {'load', 'store', 'alloca', 'getelementptr'}
BRANCH_OPS = {'br', 'switch', 'indirectbr'}
CALL_OPS = {'call', 'invoke'}
COMPARE_OPS = {'icmp', 'fcmp'}
CAST_OPS = {
    'bitcast', 'sext', 'zext', 'trunc', 'fpext', 'fptrunc',
    'fptosi', 'sitofp', 'uitofp', 'fptoui', 'ptrtoint', 'inttoptr'
}

EDGE_TYPE_MAP = {"tree": 0, "forward": 1, "back": 2, "cross": 3}


def _extract_opcode(instr):
    """Extract the LLVM IR opcode from an instruction string."""
    tokens = instr.split()
    if not tokens:
        return None
    if '=' in tokens:
        try:
            eq_idx = tokens.index('=')
            if eq_idx + 1 < len(tokens):
                return tokens[eq_idx + 1]
        except ValueError:
            pass
    return tokens[0]


def _is_conditional_branch(block):
    """Check if block ends with a conditional branch (br i1 ...)."""
    for instr in reversed(block["instructions"]):
        stripped = instr.strip()
        if stripped.startswith("br i1"):
            return True
        if stripped.startswith("br ") or stripped.startswith("ret") or stripped.startswith("switch"):
            return False
    return False


def compute_block_features(block, loop_info=None, succs=None, preds=None):
    """
    Compute a rich feature vector for a basic block.
    Returns a dict of 20 numeric features.
    """

    instrs = block["instructions"]
    label = block["label"]

    # Original 9 features
    features = {
        "n_instructions": len(instrs),
        "n_arithmetic": 0,
        "n_memory": 0,
        "n_branches": 0,
        "n_calls": 0,
        "n_comparisons": 0,
        "n_phi": 0,
        "n_cast": 0,
        "has_return": 0,
    }

    # New instruction-level counts
    n_select = 0
    n_gep = 0

    for instr in instrs:
        op = _extract_opcode(instr)
        if op is None:
            continue

        if op in ARITHMETIC_OPS:
            features["n_arithmetic"] += 1
        elif op in MEMORY_OPS:
            features["n_memory"] += 1
            if op == 'getelementptr':
                n_gep += 1
        elif op in BRANCH_OPS:
            features["n_branches"] += 1
        elif op in CALL_OPS:
            features["n_calls"] += 1
        elif op in COMPARE_OPS:
            features["n_comparisons"] += 1
        elif op == 'phi':
            features["n_phi"] += 1
        elif op in CAST_OPS:
            features["n_cast"] += 1
        elif op == 'ret':
            features["has_return"] = 1
        elif op == 'select':
            n_select += 1

    # Dataflow features
    df = compute_dataflow_features(block)
    features["n_defs"] = df["n_defs"]
    features["n_uses"] = df["n_uses"]
    features["n_live_in_estimate"] = df["n_live_in_estimate"]

    # Loop features
    features["loop_depth"] = 0
    features["loop_body_size"] = 0
    features["n_loop_exits"] = 0
    features["is_loop_header"] = 0

    if loop_info:
        for loop in loop_info:
            if label in loop["body"]:
                features["loop_depth"] = max(features["loop_depth"], loop["depth"] + 1)
            if label == loop["header"]:
                features["is_loop_header"] = 1
                features["loop_body_size"] = loop["body_size"]
                features["n_loop_exits"] = loop["n_exits"]

    # Structural features
    features["n_successors"] = len(succs.get(label, [])) if succs else 0
    features["n_predecessors"] = len(preds.get(label, [])) if preds else 0
    features["n_select"] = n_select
    features["n_gep"] = n_gep

    # Function membership
    features["function_id"] = block.get("function_id", 0)

    return features


def compute_graph_features(blocks, edges):
    """
    Compute program-level summary features from the CFG.
    """

    n_blocks = len(blocks)
    n_edges = len(edges)
    cyclomatic = n_edges - n_blocks + 2
    total_instrs = sum(len(b["instructions"]) for b in blocks)

    return {
        "n_blocks": n_blocks,
        "n_edges": n_edges,
        "cyclomatic_complexity": cyclomatic,
        "total_instructions": total_instrs,
        "avg_block_size": total_instrs / max(n_blocks, 1),
    }


def export_cfg(blocks, edges, output_path="cfg.json"):
    """
    Export CFG as JSON v2 with:
    - 20-dim per-block features
    - Edge features (type, is_back_edge, is_conditional)
    - Loop info and dominator tree
    """

    # Build adjacency
    succs = defaultdict(list)
    preds = defaultdict(list)
    for src, dst in edges:
        succs[src].append(dst)
        preds[dst].append(src)

    # Compute advanced analysis
    idom = compute_dominators(blocks, edges)
    edge_classes = classify_edges(blocks, edges, idom)
    loop_info = detect_loops(blocks, edges, idom, edge_classes)

    # Build edge class lookup
    edge_type_lookup = {}
    for src, dst, etype in edge_classes:
        edge_type_lookup[(src, dst)] = etype

    # Build nodes with features
    nodes_with_features = []
    for block in blocks:
        feat = compute_block_features(block, loop_info=loop_info, succs=succs, preds=preds)
        nodes_with_features.append({
            "label": block["label"],
            "instructions": block["instructions"],
            "features": feat
        })

    # Build edges with features
    edges_with_features = []
    for src, dst in edges:
        etype = edge_type_lookup.get((src, dst), "cross")
        is_back = 1 if etype == "back" else 0
        block = next((b for b in blocks if b["label"] == src), None)
        is_conditional = 1 if block and _is_conditional_branch(block) else 0

        edges_with_features.append({
            "src": src,
            "dst": dst,
            "type": etype,
            "features": [EDGE_TYPE_MAP.get(etype, 3), is_back, is_conditional]
        })

    graph_features = compute_graph_features(blocks, edges)

    cfg = {
        "cfg_version": 2,
        "nodes": nodes_with_features,
        "edges": edges_with_features,
        "graph_features": graph_features,
        "loop_info": [
            {"header": l["header"], "body": l["body"], "depth": l["depth"],
             "n_exits": l["n_exits"], "body_size": l["body_size"]}
            for l in loop_info
        ],
        "dominator_tree": {k: v for k, v in idom.items() if v is not None},
    }

    with open(output_path, "w") as f:
        json.dump(cfg, f, indent=2)
