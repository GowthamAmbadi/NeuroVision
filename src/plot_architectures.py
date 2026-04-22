"""
Plot Keras architecture diagrams for Custom CNN, VGG16, and ResNet50.

- Tries keras.utils.plot_model (needs pydot + Graphviz on PATH).
- Falls back to a matplotlib schematic (no external graph tools).

Always writes *_summary.txt (layer list from model.summary()).
"""
import os
import sys
from io import StringIO
from typing import Optional

import matplotlib.pyplot as plt

# Allow running as script from repo root or from src/
_SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
if _SCRIPT_DIR not in sys.path:
    sys.path.insert(0, _SCRIPT_DIR)

from tensorflow.keras.utils import plot_model

from models import build_custom_cnn, build_vgg16_model, build_resnet50_model

OUTPUT_DIR = "architecture_diagrams"
INPUT_SHAPE = (224, 224, 3)


def _build_vgg_no_weights(shape):
    return build_vgg16_model(shape, weights=None)


def _build_resnet_no_weights(shape):
    return build_resnet50_model(shape, weights=None)


# (file_key, title, builder, backbone_caption for transfer-learning schematic)
MODELS = [
    ("custom_cnn", "Custom CNN", build_custom_cnn, None),
    (
        "vgg16",
        "VGG16 (transfer learning)",
        _build_vgg_no_weights,
        "VGG16 backbone — ImageNet weights, include_top=False, all base layers frozen",
    ),
    (
        "resnet50",
        "ResNet50 (transfer learning)",
        _build_resnet_no_weights,
        "ResNet50 backbone — ImageNet weights, include_top=False, all base layers frozen",
    ),
]


def summary_to_file(model, path: str) -> None:
    buf = StringIO()
    model.summary(print_fn=lambda line: buf.write(line + "\n"))
    with open(path, "w", encoding="utf-8") as f:
        f.write(buf.getvalue())


def _layer_one_line(layer) -> str:
    cls = layer.__class__.__name__
    name = getattr(layer, "name", "")
    bits = [cls]
    if cls == "Conv2D":
        bits.append(f"{layer.filters}×{layer.kernel_size} filters")
    elif cls == "Dense":
        bits.append(f"{layer.units} units")
    elif cls == "MaxPooling2D":
        bits.append(f"pool {layer.pool_size}")
    elif cls == "Dropout":
        bits.append(f"rate={layer.rate}")
    elif cls == "GlobalAveragePooling2D":
        bits.append("spatial → vector")
    sh = ""
    try:
        sh = layer.output_shape
        if isinstance(sh, list):
            sh = sh[-1] if sh else ""
    except Exception:
        try:
            sh = layer.compute_output_shape((None,) + INPUT_SHAPE)
        except Exception:
            sh = ""
    if sh != "" and sh is not None:
        bits.append(f"out {sh}")
    return f"{' — '.join(bits)}  ({name})"


def _ensure_built(model):
    try:
        if not model.built:
            model.build((None,) + INPUT_SHAPE)
    except Exception:
        pass


def draw_schematic_matplotlib(
    model, title: str, out_path: str, backbone_caption: Optional[str]
) -> None:
    _ensure_built(model)
    layers = list(model.layers)
    gap_idx = next(
        (i for i, L in enumerate(layers) if L.__class__.__name__ == "GlobalAveragePooling2D"),
        None,
    )

    if gap_idx is not None and gap_idx > 0 and backbone_caption:
        rows = [
            backbone_caption + f"\n({gap_idx} layers in frozen trunk)",
        ]
        rows.extend(_layer_one_line(L) for L in layers[gap_idx:])
    else:
        rows = [_layer_one_line(L) for L in layers]

    body = "\n\n↓\n\n".join(rows)
    fig_h = min(120, max(6, 0.22 * len(rows) + 2))
    fig, ax = plt.subplots(figsize=(11, fig_h))
    ax.set_axis_off()
    ax.set_title(title, fontsize=14, fontweight="bold", pad=12)
    ax.text(
        0.02,
        0.98,
        body,
        transform=ax.transAxes,
        va="top",
        ha="left",
        fontsize=9,
        family="monospace",
        wrap=False,
    )
    plt.tight_layout()
    plt.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close()


def plot_with_graphviz(model, png_path: str, dpi: int) -> bool:
    try:
        plot_model(
            model,
            to_file=png_path,
            show_shapes=True,
            show_layer_names=True,
            rankdir="TB",
            dpi=dpi,
            expand_nested=False,
        )
    except Exception as e:
        print(f"  plot_model: {e}")
        return False
    if os.path.isfile(png_path) and os.path.getsize(png_path) > 0:
        return True
    print(
        "  plot_model produced no file (install pydot + Graphviz: "
        "https://graphviz.org/download/)."
    )
    return False


def main():
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    print(f"Output directory: {OUTPUT_DIR}/")

    for key, title, builder, backbone_caption in MODELS:
        print(f"\n{title}...")
        model = builder(INPUT_SHAPE)
        base = os.path.join(OUTPUT_DIR, key)
        txt_path = f"{base}_summary.txt"
        summary_to_file(model, txt_path)
        print(f"  Saved text summary: {txt_path}")

        dpi = 96 if key == "custom_cnn" else 48
        png_graph = f"{base}_architecture_graph.png"
        png_schematic = f"{base}_architecture.png"

        used_graphviz = plot_with_graphviz(model, png_graph, dpi=dpi)
        if used_graphviz:
            print(f"  Saved Keras graph (Graphviz): {png_graph}")

        draw_schematic_matplotlib(model, title, png_schematic, backbone_caption)
        print(f"  Saved schematic (matplotlib): {png_schematic}")

    print("\nDone.")


if __name__ == "__main__":
    main()
