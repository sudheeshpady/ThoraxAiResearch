"""
Coordinate Mapper — Maps backend Grad-CAM coordinates to GLB model space.

This module provides a deterministic, calibration-based coordinate transformation
that ensures hotspot positions from the backend always align with the 3D lung model
in the frontend, regardless of UI changes.

The mapping is:
    backend_coord (LUNG_*_RANGE space) → GLB native space → frontend scene space

GLB native bounds (from inspect_glb.py):
    X: [-1.320, 1.347]  (size: 2.666)
    Y: [-1.362, 1.491]  (size: 2.853)
    Z: [-1.160, 0.843]  (size: 2.003)
    Center: [0.013, 0.064, -0.158]

Backend LUNG_*_RANGE:
    X: [-1.8, 1.8]      (size: 3.6)
    Y: [-1.5, 1.8]      (size: 3.3)
    Z: [-1.1, 1.1]      (size: 2.2)

Frontend scene space (GLB at position [0, 1.0, -0.4] with scale 0.2):
    The GLB model is rendered inside a <group> with these transforms.
    Hotspots placed inside the same group inherit the transforms.
"""

import json
import os

# Backend coordinate ranges (from main.py)
BACKEND_X_RANGE = (-1.8, 1.8)
BACKEND_Y_RANGE = (-1.5, 1.8)
BACKEND_Z_RANGE = (-1.1, 1.1)

# GLB native bounds (from glb_calibration.json)
CALIBRATION_PATH = os.path.join(os.path.dirname(__file__), "glb_calibration.json")


def _load_glb_bounds():
    """Load GLB bounds from calibration file, or use hardcoded defaults."""
    if os.path.exists(CALIBRATION_PATH):
        with open(CALIBRATION_PATH, "r") as f:
            cal = json.load(f)
        bounds = cal["global_bounds"]
        return {
            "min": bounds["min"],
            "max": bounds["max"],
            "center": bounds["center"],
            "size": bounds["size"],
        }
    else:
        # Fallback to hardcoded values from inspect_glb.py output
        return {
            "min": [-1.3199119567871094, -1.3623759746551514, -1.1599507331848145],
            "max": [1.346556544303894, 1.4907822608947754, 0.843193531036377],
            "center": [0.013322293758392334, 0.06420314311981201, -0.15837860107421875],
            "size": [2.6664685010910034, 2.8531582355499268, 2.0031442642211914],
        }


GLB_BOUNDS = _load_glb_bounds()


def backend_to_glb(x: float, y: float, z: float) -> tuple[float, float, float]:
    """
    Map a backend coordinate (from _project_to_3d) to GLB native space.

    The mapping normalizes the backend coordinate to [0,1] within LUNG_*_RANGE,
    then linearly maps to the GLB's native bounding box.

    Args:
        x: Backend X coordinate (left-right, -1.8 to 1.8)
        y: Backend Y coordinate (vertical, -1.5 to 1.8)
        z: Backend Z coordinate (depth, -1.1 to 1.1)

    Returns:
        (x_glb, y_glb, z_glb) in GLB native coordinate space
    """
    # Normalize backend coords to [0, 1]
    nx = (x - BACKEND_X_RANGE[0]) / (BACKEND_X_RANGE[1] - BACKEND_X_RANGE[0])
    ny = (y - BACKEND_Y_RANGE[0]) / (BACKEND_Y_RANGE[1] - BACKEND_Y_RANGE[0])
    nz = (z - BACKEND_Z_RANGE[0]) / (BACKEND_Z_RANGE[1] - BACKEND_Z_RANGE[0])

    # Clamp to [0, 1] to prevent out-of-bounds positions
    nx = max(0.0, min(1.0, nx))
    ny = max(0.0, min(1.0, ny))
    nz = max(0.0, min(1.0, nz))

    # Map to GLB native space
    x_glb = GLB_BOUNDS["min"][0] + nx * GLB_BOUNDS["size"][0]
    y_glb = GLB_BOUNDS["min"][1] + ny * GLB_BOUNDS["size"][1]
    z_glb = GLB_BOUNDS["min"][2] + nz * GLB_BOUNDS["size"][2]

    return (round(x_glb, 4), round(y_glb, 4), round(z_glb, 4))


def lobe_zone_from_glb(y: float, side: str) -> str:
    """
    Determine the lobe zone (Upper/Middle/Lower) from a GLB-native Y coordinate.

    Uses the GLB's actual Y bounds to compute relative position within the lung.

    Args:
        y: GLB-native Y coordinate
        side: 'Left' or 'Right'

    Returns:
        Lobe name string (e.g., "Upper Right Lobe")
    """
    # Compute relative vertical position within the lung
    lung_y_min = GLB_BOUNDS["min"][1]
    lung_y_max = GLB_BOUNDS["max"][1]
    lung_height = lung_y_max - lung_y_min

    relative_y = (y - lung_y_min) / lung_height

    # Map to zones: top 33% = Upper, middle 33% = Middle, bottom 33% = Lower
    if relative_y > 0.67:
        zone = "Upper"
    elif relative_y > 0.33:
        zone = "Middle"
    else:
        zone = "Lower"

    # Left lung has no anatomical middle lobe
    if side == "Left" and zone == "Middle":
        zone = "Lower"

    return f"{zone} {side} Lobe"


def test_mapping():
    """Test the coordinate mapping with known values."""
    print("Coordinate Mapper Test")
    print("=" * 60)
    print(
        f"Backend ranges: X={BACKEND_X_RANGE}, Y={BACKEND_Y_RANGE}, Z={BACKEND_Z_RANGE}"
    )
    print(f"GLB bounds: min={GLB_BOUNDS['min']}, max={GLB_BOUNDS['max']}")
    print()

    # Test cases: backend coord → expected GLB coord
    test_cases = [
        # Center of backend space should map to center of GLB space
        (0.0, 0.15, 0.0, "Center"),
        # Right lung, upper zone
        (1.0, 1.0, 0.0, "Right Upper"),
        # Left lung, lower zone
        (-1.0, -1.0, 0.0, "Left Lower"),
        # Right lung, lower zone (typical pleural effusion)
        (0.61, -0.14, -0.03, "Pleural Effusion example"),
    ]

    for x, y, z, desc in test_cases:
        x_glb, y_glb, z_glb = backend_to_glb(x, y, z)
        side = "Right" if x > 0 else "Left"
        lobe = lobe_zone_from_glb(y_glb, side)
        print(f"{desc}:")
        print(f"  Backend:  ({x:6.2f}, {y:6.2f}, {z:6.2f})")
        print(f"  GLB:      ({x_glb:6.3f}, {y_glb:6.3f}, {z_glb:6.3f})")
        print(f"  Lobe:     {lobe}")
        print()


if __name__ == "__main__":
    test_mapping()
