"""Рисува дърво на решенията: речник, построен с id3 в тетрадката, или DecisionTreeClassifier.

    from tree_drawing import draw_tree
    draw_tree(golf_id3, title="Дървото на ID3 за голф")
    draw_tree(golf_tree, feature_names=list(X_golf.columns))

Във всеки възел са въпросът или класът и колко примера от всеки клас стигат до възела.
Листата са оцветени според най-честия си клас.
"""
import matplotlib.pyplot as plt
from matplotlib.font_manager import FontProperties
from matplotlib.patches import FancyBboxPatch
from matplotlib.textpath import TextPath

INK, MUTED, LINE, QUESTION = "#1a1a1a", "#555555", "#b5b5ad", "#4d4d4d"
PALETTE = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#6250d6", "#e34948"]
LABEL_SIZE, COUNTS_SIZE, EDGE_SIZE, TITLE_SIZE = 10.5, 9.5, 9.5, 13
# размерите са в инчове
PAD, MIN_WIDTH, BOX_HEIGHT, LEVEL, GAP, MARGIN = 0.16, 0.8, 0.62, 1.3, 0.25, 0.2
LABEL_AT = 0.7  # надписът на клона е на 70% от пътя между родителя и детето


def _text_width(text, size, bold=False):
    """Ширината на текста в инчове."""
    prop = FontProperties(weight="bold" if bold else "normal")
    return TextPath((0, 0), text, size=size, prop=prop).get_extents().width / 72


def _soft(color, share=0.17):
    """Светъл вариант на цвета за фона на листата."""
    rgb = [int(color[i:i + 2], 16) for i in (1, 3, 5)]
    return "#" + "".join(f"{round(255 - (255 - c) * share):02x}" for c in rgb)


def _from_id3(tree):
    """Речникът от id3 във вида, който се рисува."""
    if "class" in tree:
        return {"label": str(tree["class"]), "counts": tree["counts"], "children": []}
    children = [(str(value), _from_id3(subtree)) for value, subtree in tree["branches"].items()]
    return {"label": f"{tree['attribute']}?", "counts": tree["counts"], "children": children}


def _from_sklearn(model, feature_names):
    """DecisionTreeClassifier във вида, който се рисува. Клонът "да" е вляво."""
    if not hasattr(model, "classes_"):
        raise ValueError("draw_tree рисува само дървета за класификация")
    tree = model.tree_
    names = list(feature_names) if feature_names is not None else [f"x{i}" for i in range(tree.n_features)]
    prefixes = [name.rsplit("_", 1)[0] for name in names]

    def build(i):
        value = tree.value[i][0]
        if abs(value.sum() - 1) < 1e-6:  # новите версии пазят дяловете на класовете, а не броя
            value = value * tree.n_node_samples[i]
        counts = {str(c): int(round(v)) for c, v in zip(model.classes_, value)}
        left, right = tree.children_left[i], tree.children_right[i]
        if left == -1:
            return {"label": max(counts, key=counts.get), "counts": counts, "children": []}
        name, threshold = names[tree.feature[i]], float(tree.threshold[i])
        # колона от pd.get_dummies, например outlook_Overcast: въпросът е "outlook = Overcast?"
        if abs(threshold - 0.5) < 1e-6 and "_" in name and prefixes.count(name.rsplit("_", 1)[0]) > 1:
            column, category = name.rsplit("_", 1)
            return {"label": f"{column} = {category}?", "counts": counts,
                    "children": [("да", build(right)), ("не", build(left))]}
        return {"label": f"{name} ≤ {round(threshold, 2):g}?", "counts": counts,
                "children": [("да", build(left)), ("не", build(right))]}

    return build(0)


def _measure(node, classes):
    """Ширината на кутията и на цялото поддърво."""
    node["text"] = ", ".join(f"{node['counts'][c]} {c}" for c in classes if node["counts"].get(c, 0) > 0)
    node["width"] = max(MIN_WIDTH, _text_width(node["label"], LABEL_SIZE, bold=True) + 2 * PAD,
                        _text_width(node["text"], COUNTS_SIZE) + 2 * PAD)
    depth = 0
    for label, child in node["children"]:
        depth = max(depth, _measure(child, classes) + 1)
        # надписите на съседните клонове са по-близо един до друг от децата, затова им трябва място
        child["span"] = max(child["span"], _text_width(label, EDGE_SIZE) / LABEL_AT + 0.1)
    node["children_width"] = sum(child["span"] for _, child in node["children"]) \
        + GAP * max(len(node["children"]) - 1, 0)
    node["span"] = max(node["width"], node["children_width"])
    return depth


def _place(node, left, depth):
    """Децата са едно до друго, а родителят е над средата между първото и последното."""
    node["depth"] = depth
    if not node["children"]:
        node["x"] = left + node["span"] / 2
        return
    x = left + (node["span"] - node["children_width"]) / 2
    for _, child in node["children"]:
        _place(child, x, depth + 1)
        x += child["span"] + GAP
    node["x"] = (node["children"][0][1]["x"] + node["children"][-1][1]["x"]) / 2


def draw_tree(tree, feature_names=None, title=None):
    """Рисува дървото. tree е речник от id3 или обучен DecisionTreeClassifier."""
    root = _from_sklearn(tree, feature_names) if hasattr(tree, "tree_") else _from_id3(tree)
    classes = sorted(root["counts"], key=lambda c: (-root["counts"][c], str(c)))
    colors = {c: PALETTE[i] if i < len(PALETTE) else QUESTION for i, c in enumerate(classes)}
    depth = _measure(root, classes)
    width = max(root["span"] + 2 * MARGIN, 4.0)
    _place(root, (width - root["span"]) / 2, 0)
    top = 0.5 if title else 0.0
    height = top + depth * LEVEL + BOX_HEIGHT + 2 * MARGIN

    fig = plt.figure(figsize=(width, height))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set(xlim=(0, width), ylim=(0, height))
    ax.axis("off")
    if title:
        ax.text(MARGIN, height - MARGIN, title, fontsize=TITLE_SIZE, fontweight="bold", color=INK, va="top")

    def y_of(node):
        return height - top - MARGIN - BOX_HEIGHT / 2 - node["depth"] * LEVEL

    def draw(node):
        x, y = node["x"], y_of(node)
        for label, child in node["children"]:
            cx, top, bottom = child["x"], y - BOX_HEIGHT / 2, y_of(child) + BOX_HEIGHT / 2
            ax.plot([x, cx], [top, bottom], color=LINE, linewidth=1.3, zorder=1)
            ax.text(x + LABEL_AT * (cx - x), top + LABEL_AT * (bottom - top), label, ha="center", va="center", fontsize=EDGE_SIZE, color=MUTED,
                    zorder=2, bbox={"facecolor": "white", "edgecolor": "none", "pad": 1.5})
            draw(child)
        if node["children"]:
            face, edge = "white", QUESTION
        else:
            edge = colors[node["label"]]
            face = _soft(edge)
        w = node["width"]
        ax.add_patch(FancyBboxPatch((x - w / 2, y - BOX_HEIGHT / 2), w, BOX_HEIGHT, zorder=3,
                                    boxstyle="round,pad=0,rounding_size=0.08",
                                    facecolor=face, edgecolor=edge, linewidth=1.4))
        ax.text(x, y + 0.11, node["label"], ha="center", va="center", fontsize=LABEL_SIZE, fontweight="bold",
                color=INK, zorder=4)
        ax.text(x, y - 0.14, node["text"], ha="center", va="center", fontsize=COUNTS_SIZE, color=MUTED, zorder=4)

    draw(root)
    plt.show()
