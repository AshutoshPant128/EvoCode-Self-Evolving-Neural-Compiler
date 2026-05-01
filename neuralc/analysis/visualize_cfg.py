import json
from graphviz import Digraph


def visualize_cfg(cfg_path="cfg.json", output_path="cfg_graph"):
    """
    Render the CFG as a PNG image using Graphviz.
    Nodes are annotated with feature counts and color-coded by type:
      - Green: entry block
      - Yellow: loop headers (phi nodes or detected loops)
      - Coral: exit blocks (has return)
      - Blue: normal blocks
    Back edges are highlighted in red.
    """

    with open(cfg_path) as f:
        data = json.load(f)

    cfg_version = data.get("cfg_version", 1)

    # Identify loop headers from loop_info
    loop_headers = set()
    if "loop_info" in data:
        for loop in data["loop_info"]:
            loop_headers.add(loop["header"])

    dot = Digraph(
        graph_attr={"rankdir": "TB", "fontname": "Helvetica"},
        node_attr={"shape": "box", "style": "filled,rounded",
                   "fontname": "Helvetica", "fontsize": "10"},
        edge_attr={"fontname": "Helvetica", "fontsize": "9"},
    )

    for node in data["nodes"]:
        feat = node.get("features", {})

        # Build label with feature summary
        label_lines = [node["label"]]
        if feat:
            parts = []
            if feat.get("n_instructions", 0):
                parts.append(f"instr:{feat['n_instructions']}")
            if feat.get("n_memory", 0):
                parts.append(f"mem:{feat['n_memory']}")
            if feat.get("n_arithmetic", 0):
                parts.append(f"arith:{feat['n_arithmetic']}")
            if feat.get("n_calls", 0):
                parts.append(f"call:{feat['n_calls']}")
            if feat.get("n_comparisons", 0):
                parts.append(f"cmp:{feat['n_comparisons']}")
            if feat.get("loop_depth", 0):
                parts.append(f"loop:{feat['loop_depth']}")
            if parts:
                label_lines.append(" | ".join(parts))

        label = "\n".join(label_lines)

        # Color by block type
        if node["label"] in loop_headers or feat.get("is_loop_header", 0):
            color = "#FFFFCC"  # yellow — loop header
        elif feat.get("has_return", 0):
            color = "#FFB3B3"  # coral — exit block
        elif node["label"] == "entry":
            color = "#B3FFB3"  # green — entry block
        elif feat.get("loop_depth", 0) > 0:
            color = "#D4E6FF"  # light blue — loop body
        else:
            color = "#B3D9FF"  # blue — normal

        dot.node(node["label"], label=label, fillcolor=color)

    # Draw edges
    if cfg_version >= 2:
        for edge in data["edges"]:
            attrs = {}
            if edge.get("type") == "back":
                attrs = {"color": "red", "style": "bold", "label": "back"}
            dot.edge(edge["src"], edge["dst"], **attrs)
    else:
        for src, dst in data["edges"]:
            dot.edge(src, dst)

    dot.render(output_path, format="png", cleanup=True)
