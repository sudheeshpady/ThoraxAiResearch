"""
GLB Model Inspector — Extracts bounding boxes, mesh names, and coordinate ranges
from the 3D lung model used in the frontend.

This script runs on the GLB file and outputs calibration data that the backend
uses to map Grad-CAM coordinates to the model's native coordinate space.

Usage:
  python inspect_glb.py

Output:
  glb_calibration.json — Contains mesh bounds, center, scale, and coordinate mapping
"""

import json
import struct
import numpy as np

GLB_PATH = "C:/Users/sudhe/projects/Thorax AI Reasearch/frontend/public/models/case240_manual_set1.glb"
OUTPUT_PATH = "C:/Users/sudhe/projects/Thorax AI Reasearch/backend/glb_calibration.json"


def inspect_glb():
    with open(GLB_PATH, "rb") as f:
        data = f.read()

    # Parse GLB header
    magic, version, length = struct.unpack("<III", data[:12])
    print(f"GLB version: {version}")
    print(f"Total size: {length} bytes")

    # Parse JSON chunk
    offset = 12
    chunk_length = struct.unpack("<I", data[offset : offset + 4])[0]
    chunk_type = struct.unpack("<I", data[offset + 4 : offset + 8])[0]

    if chunk_type != 0x4E4F534A:  # JSON chunk type
        raise ValueError(f"Expected JSON chunk, got type 0x{chunk_type:08X}")

    json_data = json.loads(data[offset + 8 : offset + 8 + chunk_length])

    # Extract node information
    print(f"\nNodes: {len(json_data.get('nodes', []))}")
    node_info = []
    for i, node in enumerate(json_data.get("nodes", [])):
        name = node.get("name", f"node_{i}")
        mesh_idx = node.get("mesh", None)
        children = node.get("children", [])
        translation = node.get("translation", [0, 0, 0])
        scale = node.get("scale", [1, 1, 1])
        rotation = node.get("rotation", [0, 0, 0, 1])

        node_info.append(
            {
                "index": i,
                "name": name,
                "mesh": mesh_idx,
                "children": children,
                "translation": translation,
                "scale": scale,
                "rotation": rotation,
            }
        )
        print(
            f"  [{i}] name={name}, mesh={mesh_idx}, children={len(children)}, "
            f"translate={translation}, scale={scale}"
        )

    # Extract mesh information
    print(f"\nMeshes: {len(json_data.get('meshes', []))}")
    mesh_info = []
    for i, mesh in enumerate(json_data.get("meshes", [])):
        primitives = mesh.get("primitives", [])
        print(f"  mesh[{i}]: {len(primitives)} primitives")
        for j, prim in enumerate(primitives):
            mode = prim.get("mode", 4)  # 4 = TRIANGLES
            indices = prim.get("indices", None)
            attributes = prim.get("attributes", {})
            mesh_info.append(
                {
                    "mesh_index": i,
                    "primitive_index": j,
                    "mode": mode,
                    "indices": indices,
                    "attributes": attributes,
                }
            )

    # Extract accessor data for bounding boxes
    if "accessors" in json_data:
        print(f"\nAccessors: {len(json_data['accessors'])}")
        for i, acc in enumerate(json_data["accessors"]):
            count = acc.get("count", 0)
            comp_type = acc.get("componentType", 0)
            type_name = acc.get("type", "UNKNOWN")
            min_val = acc.get("min", None)
            max_val = acc.get("max", None)
            print(
                f"  accessor[{i}]: count={count}, type={type_name}, "
                f"min={min_val}, max={max_val}"
            )

    # Find lung meshes by name
    lung_meshes = {}
    for node in node_info:
        name_lower = node["name"].lower()
        if "lung" in name_lower:
            lung_meshes[node["name"]] = node

    print(f"\nLung meshes found: {list(lung_meshes.keys())}")

    # Compute overall bounding box from all mesh data
    all_mins = []
    all_maxs = []
    for acc in json_data.get("accessors", []):
        if "min" in acc and "max" in acc and len(acc["min"]) == 3:
            all_mins.append(acc["min"])
            all_maxs.append(acc["max"])

    if all_mins and all_maxs:
        global_min = np.min(all_mins, axis=0)
        global_max = np.max(all_maxs, axis=0)
        print(f"\nGlobal bounding box:")
        print(f"  Min: {global_min}")
        print(f"  Max: {global_max}")
        print(f"  Center: {(global_min + global_max) / 2}")
        print(f"  Size: {global_max - global_min}")
    else:
        global_min = np.array([-1, -1, -1])
        global_max = np.array([1, 1, 1])
        print("\nCould not determine global bounding box from accessors")
        print(f"  Using default: min={global_min}, max={global_max}")

    # Save calibration data
    calibration = {
        "nodes": node_info,
        "meshes": mesh_info,
        "lung_meshes": list(lung_meshes.keys()),
        "global_bounds": {
            "min": global_min.tolist(),
            "max": global_max.tolist(),
            "center": ((global_min + global_max) / 2).tolist(),
            "size": (global_max - global_min).tolist(),
        },
        "scenes": json_data.get("scenes", []),
        "scene": json_data.get("scene", 0),
    }

    with open(OUTPUT_PATH, "w") as f:
        json.dump(calibration, f, indent=2)

    print(f"\nCalibration data saved to: {OUTPUT_PATH}")
    return calibration


if __name__ == "__main__":
    inspect_glb()
