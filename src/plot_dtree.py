import matplotlib.pyplot as plt
import json
import sys
from src.dtree_learner import CONFIG_VARS
from graphviz import Digraph


def dtree_to_graphviz(node, graph, parent=None, edge_label=""):
    if node.get("children") is None:  # Leaf
        label = str(node.get("classification"))
        # label = "safe" if label == "true" else "unsafe"
        node_id = str(id(node))
        graph.node(
            node_id, f"{label}", shape="box", style="filled", fillcolor="lightgreen"
        )
        if parent:
            graph.edge(parent, node_id, label=edge_label)
        return

    # Internal node
    attribute = node.get("attribute", "")
    cut = node.get("cut", "")
    node_id = str(id(node))
    graph.node(
        node_id,
        f"{attribute} ≤ {cut}",
        shape="box",
        style="filled",
        fillcolor="lightblue",
    )
    if parent:
        graph.edge(parent, node_id, label=edge_label)

    children = node.get("children", [])
    if len(children) == 2:
        dtree_to_graphviz(children[0], graph, node_id, "T")
        dtree_to_graphviz(children[1], graph, node_id, "F")


def plot_dtree(dtree_path: str, save_path="dtree.png"):
    with open(dtree_path, "r") as f:
        root = json.load(f)

    fig, ax = plt.subplots(figsize=(18, 12))
    ax.axis("off")

    # Map each feature to a color
    feature_colors = {}
    color_cycle = plt.cm.tab20.colors  # 20 distinct colors
    color_index = 0

    def get_color(feature):
        nonlocal color_index
        if feature not in feature_colors:
            feature_colors[feature] = color_cycle[color_index % len(color_cycle)]
            color_index += 1
        return feature_colors[feature]

    # Compute tree width for horizontal scaling
    def compute_width(node):
        if node.get("children") is None:
            return 1
        left, right = node.get("children", [None, None])
        return compute_width(left) + compute_width(right)

    tree_width = compute_width(root)

    # Recursive plotting
    def plot_node(node, x, y, dx):
        if node.get("children") is None:  # Leaf
            label = node.get("classification")
            ax.text(
                x,
                y,
                f"Label: {label}",
                ha="center",
                va="center",
                bbox=dict(boxstyle="round", facecolor="lightgreen"),
            )
            return x  # Leaf occupies this x-position

        # Internal node
        attribute = node.get("attribute", "")
        cut = node.get("cut", "")
        node_color = get_color(attribute)
        ax.text(
            x,
            y,
            f"{attribute} ≤ {cut}",
            ha="center",
            va="center",
            bbox=dict(boxstyle="round", facecolor="lightblue"),
        )

        children = node.get("children", [])
        if len(children) != 2:
            ax.text(x, y - 0.5, "ERROR: children != 2", color="red", ha="center")
            return x

        left, right = children
        child_y = y - 2

        # Compute widths for proportional horizontal spacing
        left_width = compute_width(left)
        right_width = compute_width(right)
        total_width = left_width + right_width
        left_x = x - dx * right_width / total_width
        right_x = x + dx * left_width / total_width

        # Plot children
        plot_node(left, left_x, child_y, dx * 0.6)
        plot_node(right, right_x, child_y, dx * 0.6)

        # Connect edges with color-coded branch
        ax.plot([x, left_x], [y - 0.2, child_y + 0.2], color=node_color, linewidth=2)
        ax.plot([x, right_x], [y - 0.2, child_y + 0.2], color=node_color, linewidth=2)

        # Optional: label edges T/F
        ax.text((x + left_x) / 2, (y + child_y) / 2, "T", color="green", fontsize=10)
        ax.text((x + right_x) / 2, (y + child_y) / 2, "F", color="red", fontsize=10)

    # Start plotting
    plot_node(root, x=0, y=0, dx=tree_width * 0.6)

    plt.tight_layout()
    plt.savefig(save_path, dpi=200)
    print(f"Decision tree plot saved to {save_path}")


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: python plot_dtree.py <dtree_json_path> [output_image_path]")
        sys.exit(1)
    dtree_path = sys.argv[1]
    output_path = sys.argv[2] if len(sys.argv) > 2 else "dtree"
    root = None
    with open(dtree_path, "r") as f:
        root = json.load(f)
    dot = Digraph(format="png")
    dtree_to_graphviz(root, dot)
    dot.render(output_path)
    print(f"Decision tree graphviz saved to {output_path}.png")
