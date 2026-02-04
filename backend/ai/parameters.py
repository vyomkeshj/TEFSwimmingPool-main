import os

path_root = os.path.dirname(os.path.abspath(__file__))
sensitivity = 0.5
Model_input_dim = 1024
approaches = {0: "GRID", 1: "RGB"}

MODEL_DIR = os.environ.get("MODEL_DIR", os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "Models"))

default_path_model_grid = os.path.join(MODEL_DIR, "model_grid.pt")
default_path_model_rgb = os.path.join(MODEL_DIR, "model_rgb.pt")

styles = {
    "water_polygons": {"color": (0, 255, 255), "name": "leakage"},
    "object_polygons": {"color": (0, 0, 255), "name": "object"},
}

