"""
Ready-made networks for the teacher and the student.

All of them are built with the project's own classes (src/model.py):
  * DynamicMLP  - a plain multi-layer perceptron
  * TensorCNN   - convolution "branches" on the calorimeter images,
                  joined by a small dense "head"

Two kinds of teacher, following Yuval's suggestion:

  TEST A - "same data": a much larger network trained on the SAME inputs
           as the student (CT+F: 45 core cells + EM2 fraction).
               cnn_same  (default)  large CNN, about 313k parameters
               mlp_same             large MLP, about 53k parameters

  TEST B - "richer data": a large network that also sees more detailed
           inputs (all 144 cells of the 12x12 EM2 image, scalars, width).
               cnn_rich             large CNN, about 143k parameters
               mlp_rich             large MLP, about 91k parameters

Students (the small network we care about):
               mlp       (default)  32 x 16 MLP on CT+F, 2,049 parameters
               cnn_e1v4             the E1+V4 CNN from the talk, 9,221 parameters
"""

from common import STUDENT_FEATURES, TEACHER_FEATURES  # also sets up sys.path
from src.model import DynamicMLP, TensorCNN

# How a CNN reads the flat input vector: each "branch" takes one feature,
# folds it back into an image (channels, height, width) and applies its
# layers. Every feature NOT used by a branch (e.g. the EM2 fraction) goes
# straight into the dense head as a plain number.

CORE_SHAPE = [5, 3, 3]    # 5 calorimeter layers, each a 3 x 3 patch
EM2_SHAPE = [1, 12, 12]   # one 12 x 12 image of the EM2 layer

PRESETS = {
    # ------------------------------------------------------------ TEST A teachers
    "cnn_same": {
        "description": "TEST A: large CNN on the SAME inputs as the student (CT+F), "
                       "about 313k parameters, head 256 x 128 x 64.",
        "features": STUDENT_FEATURES,
        "model": {
            "name": "tensor_cnn",
            "branches": [
                # 1x1 convolution: mixes the 5 layers at each cell.
                {"feature": "core_tensors", "shape": CORE_SHAPE,
                 "layers": [{"type": "conv", "kernel": 1, "out_channels": 64}]},
                # 2x2 convolution: looks at neighbouring cells.
                {"feature": "core_tensors", "shape": CORE_SHAPE,
                 "layers": [{"type": "conv", "kernel": 2, "out_channels": 64}]},
                # Two 3x3 convolutions: sees the whole 3x3 patch at once.
                {"feature": "core_tensors", "shape": CORE_SHAPE,
                 "layers": [
                     {"type": "conv", "kernel": 3, "out_channels": 64, "pad": 1},
                     {"type": "conv", "kernel": 3, "out_channels": 64},
                 ]},
            ],
            "head": [256, 128, 64],
            "activation": "leaky_relu",
            "batchnorm": True,
        },
    },
    "mlp_same": {
        "description": "TEST A: large MLP on the SAME inputs as the student (CT+F), "
                       "256 x 128 x 64, about 53k parameters.",
        "features": STUDENT_FEATURES,
        "hidden_layers": [256, 128, 64],
    },
    # ------------------------------------------------------------ TEST B teachers
    "cnn_rich": {
        "description": "TEST B: large CNN on richer inputs (core, scalars, full 12x12 EM2, "
                       "fraction, width), about 143k parameters, head 128 x 64.",
        "features": TEACHER_FEATURES,
        "model": {
            "name": "tensor_cnn",
            "branches": [
                {"feature": "core_tensors", "shape": CORE_SHAPE,
                 "layers": [{"type": "conv", "kernel": 1, "out_channels": 32}]},
                {"feature": "core_tensors", "shape": CORE_SHAPE,
                 "layers": [{"type": "conv", "kernel": 2, "out_channels": 32}]},
                # EM2 image: 3x3 -> 3x3 -> 2x2 max-pool -> 3x3  (12x12 -> 4x4 x 32 maps)
                {"feature": "em2_all_cells", "shape": EM2_SHAPE,
                 "layers": [
                     {"type": "conv", "kernel": 3, "out_channels": 16, "pad": 1},
                     {"type": "conv", "kernel": 3, "out_channels": 32, "pad": 1},
                     {"type": "pool", "kind": "max", "size": 2},
                     {"type": "conv", "kernel": 3, "out_channels": 32},
                 ]},
            ],
            "head": [128, 64],
            "activation": "leaky_relu",
            "batchnorm": True,
        },
    },
    "mlp_rich": {
        "description": "TEST B: large MLP on richer inputs, 256 x 128 x 64, about 91k parameters.",
        "features": TEACHER_FEATURES,
        "hidden_layers": [256, 128, 64],
    },
    # ------------------------------------------------------------------ students
    "mlp": {
        "description": "The small MLP, 32 x 16 on CT+F (2,049 parameters).",
        "features": STUDENT_FEATURES,
        "hidden_layers": [32, 16],
    },
    "cnn_e1v4": {
        "description": "The E1+V4 CNN from the 21/09/2026 talk (9,221 parameters).",
        "features": ["core_tensors", "em2_all_cells", "em2_best_3x3_fraction"],
        "model": {
            "name": "tensor_cnn",
            "branches": [
                {"feature": "core_tensors", "shape": CORE_SHAPE,
                 "layers": [{"type": "conv", "kernel": 1, "out_channels": 12}]},
                {"feature": "core_tensors", "shape": CORE_SHAPE,
                 "layers": [{"type": "conv", "kernel": 2, "out_channels": 12}]},
                {"feature": "em2_all_cells", "shape": EM2_SHAPE,
                 "layers": [
                     {"type": "conv", "kernel": 3, "out_channels": 4},
                     {"type": "pool", "kind": "max", "size": 2},
                 ]},
            ],
            "head": [32, 16],
            "activation": "leaky_relu",
            "batchnorm": True,
        },
    },
}

TEACHER_CHOICES = ["cnn_same", "mlp_same", "cnn_rich", "mlp_rich", "mlp"]  # "mlp" = the current 32x16 network as teacher
STUDENT_CHOICES = ["mlp", "cnn_e1v4"]


def build(preset_name, n_inputs, layout, hidden_layers=None):
    """
    Build the network called `preset_name`.

    n_inputs : total number of input columns
    layout   : list of (feature name, first column, number of columns),
               from common.feature_layout()
    hidden_layers : optional override for the MLP presets
    """
    preset = PRESETS[preset_name]
    if "model" in preset:
        return TensorCNN(n_inputs, layout, preset["model"])
    return DynamicMLP(input_dim=n_inputs,
                      hidden_layers=list(hidden_layers or preset["hidden_layers"]))


def is_cnn(preset_name):
    return "model" in PRESETS[preset_name]
