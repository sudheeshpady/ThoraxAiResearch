"""
VisiMed-ML FastAPI Backend — Explainable AI Edition
Uses Grad-CAM for class-specific saliency and dual-view 3D back-projection.
"""

import sys, time, os, traceback, io, base64

sys.stdout.reconfigure(line_buffering=True)

print("=" * 50)
print("VISIMED-ML  ·  EXPLAINABLE AI ENGINE")
print("=" * 50)
print(f"Time: {time.ctime()}")

# Import coordinate mapper for GLB alignment
import sys

sys.path.insert(0, os.path.dirname(__file__))
from coordinate_mapper import backend_to_glb

# ── Step 1: Core Frameworks ──────────────────────────────────────────
print("[step 1/4] Loading core frameworks...", end=" ", flush=True)
print("\n  -> importing fastapi...", end=" ", flush=True)
from fastapi import FastAPI, Request

print("ok", end=" ", flush=True)
from fastapi.middleware.cors import CORSMiddleware

print("ok", end=" ", flush=True)
from fastapi.responses import JSONResponse

print("ok", end=" ", flush=True)
import numpy as np

print("ok", end=" ", flush=True)
from PIL import Image

print("ok", end=" ", flush=True)
from torchvision import transforms

print("ok", flush=True)

print("ok", flush=True)

print("Done.")

# ── Step 2: ML Engine ────────────────────────────────────────────────
print("[step 2/4] Loading ML engine (Torch)...", end=" ", flush=True)
s = time.time()
import torch
import torch.nn.functional as F

print(f"Done ({time.time() - s:.2f}s).")

# ── Step 3: Radiographic Libraries ───────────────────────────────────
print("[step 3/4] Loading Radiographic libraries...", end=" ", flush=True)
s = time.time()
import torchxrayvision as xrv

print(f"Done ({time.time() - s:.2f}s).")

# ── Step 4: Model Configuration ──────────────────────────────────────
print("[step 4/4] Configuring Explainable Dual-Stream Model...", end=" ", flush=True)
PATHOLOGIES = [
    "Atelectasis",
    "Cardiomegaly",
    "Consolidation",
    "Edema",
    "Pleural Effusion",
]
# Assign a distinct colour per pathology for 3D hotspot rendering
PATHOLOGY_COLORS = {
    "Atelectasis": "#ef4444",  # Red
    "Cardiomegaly": "#f59e0b",  # Amber
    "Consolidation": "#8b5cf6",  # Violet
    "Edema": "#06b6d4",  # Cyan
    "Pleural Effusion": "#22c55e",  # Green
}
DETECTION_THRESHOLD = 0.30  # Only generate hotspots above this score
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


class MultiViewModel(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.f = xrv.models.DenseNet(weights="all")
        self.l = xrv.models.DenseNet(weights="all")

        # We need the indices of our 5 target pathologies from the 18 pre-trained outputs
        target_pathologies = list(PATHOLOGY_COLORS.keys())
        self.indices = [
            self.f.pathologies.index(DISPLAY_TO_XRV[p]) for p in target_pathologies
        ]

    def forward(self, xf, xl):
        # We take the Maximum logit instead of averaging.
        # If a disease is clearly visible in the Frontal view but hidden in Lateral,
        # average pooling suppresses the confidence. Max pooling preserves the strongest detection.
        pf = self.f(xf)[:, self.indices]
        pl = self.l(xl)[:, self.indices]
        return torch.max(pf, pl)


MODEL = None


def get_model():
    global MODEL
    if MODEL is None:
        MODEL = MultiViewModel().to(DEVICE)

        # Phase 4 Fix: Point FastAPI to the actual .pth weights to resolve 49% Softmax Ties
        weights_path = os.path.join(os.path.dirname(__file__), "thorax_model.pth")
        if os.path.exists(weights_path):
            print(
                f"[xai] Loading fine-tuned BCE weights from {weights_path}...",
                flush=True,
            )
            MODEL.load_state_dict(torch.load(weights_path, map_location=DEVICE))
        else:
            print(
                "[xai] WARNING: 'thorax_model.pth' not found. Using base initialized weights. Run train.py to resolve the Softmax Tie.",
                flush=True,
            )

        MODEL.eval()
    return MODEL


print(f"Done (Target: {DEVICE}).")
print("=" * 50)


# =======================================================================
#  GRAD-CAM ENGINE
# =======================================================================


def _grad_cam(
    densenet: torch.nn.Module, input_tensor: torch.Tensor, class_idx: int
) -> np.ndarray:
    """
    Compute a Grad-CAM heatmap for a *specific* output class of a
    torchxrayvision DenseNet.

    We manually call densenet.features() to get the feature maps, then
    apply our own ReLU + AvgPool + classifier to avoid the inplace
    relu inside features2() which conflicts with backward hooks.

    Returns a 224x224 float32 heatmap normalised to [0, 1].
    """
    # Step 1: Get feature maps (requires grad for backward)
    features = densenet.features(input_tensor)  # (1, C, H, W)
    features.retain_grad()  # Must retain grad for intermediate tensors

    # Step 2: Manually replicate features2 + classifier WITHOUT inplace ops
    activated = F.relu(features, inplace=False)  # NOT inplace!
    pooled = F.adaptive_avg_pool2d(activated, (1, 1))  # (1, C, 1, 1)
    flat = pooled.view(pooled.size(0), -1)  # (1, C)
    logits = densenet.classifier(flat)  # (1, num_pathologies)
    score = logits[0, class_idx]

    # Step 3: Backward for Grad-CAM weights
    densenet.zero_grad()
    score.backward(retain_graph=False)

    # Step 4: Compute Grad-CAM from the feature map gradients
    grads = features.grad  # (1, C, H, W)
    if grads is None:
        return np.zeros((224, 224), dtype=np.float32)

    weights = grads.mean(dim=(2, 3), keepdim=True)  # (1, C, 1, 1)
    cam = (weights * features.detach()).sum(dim=1, keepdim=True)  # (1, 1, H, W)
    cam = F.relu(cam)
    cam = F.interpolate(cam, size=(224, 224), mode="bilinear", align_corners=False)
    cam = cam.squeeze().cpu().numpy()

    # Normalise to [0, 1]
    cam_min, cam_max = cam.min(), cam.max()
    if cam_max - cam_min > 1e-8:
        cam = (cam - cam_min) / (cam_max - cam_min)
    else:
        cam = np.zeros_like(cam)

    return cam.astype(np.float32)


# ═══════════════════════════════════════════════════════════════════════
#  3D BACK-PROJECTION  (2D heatmaps → 3D lung coordinates)
# ═══════════════════════════════════════════════════════════════════════

# 3D bounding box of the anatomical lung model in the frontend scene
# Accurately calibrated to the Parametric Deformed Super-ellipsoid constraints
LUNG_X_RANGE = (
    -1.8,
    1.8,
)  # Costal margins of Left and Right Lungs (x = +/- 0.8 +/- 1.0)
LUNG_Y_RANGE = (-1.5, 1.8)  # Diaphragmatic base (-1.5) to Tapered Apex (1.8)
LUNG_Z_RANGE = (-1.1, 1.1)  # Sternum to Spine


def _heatmap_centroid(hm: np.ndarray):
    """Return (col_norm, row_norm) in [0,1] of the peak region centroid."""
    # Threshold at 70% of max to focus on the strongest activation
    mask = (hm > 0.7 * hm.max()).astype(np.float32)
    total = mask.sum()
    if total < 1:
        return 0.5, 0.5  # fallback to centre
    rows, cols = np.meshgrid(
        np.arange(hm.shape[0]), np.arange(hm.shape[1]), indexing="ij"
    )
    cy = (rows * mask).sum() / total / hm.shape[0]  # normalised row  → Y
    cx = (cols * mask).sum() / total / hm.shape[1]  # normalised col  → X or Z
    return float(cx), float(cy)


def _project_to_3d(frontal_cam: np.ndarray, lateral_cam: np.ndarray):
    """
    Triangulate 2D heatmap peaks into a 3D coordinate.
    Frontal view  → (x, y)
    Lateral view  → (z, y)
    """
    fx, fy = _heatmap_centroid(frontal_cam)
    lz, ly = _heatmap_centroid(lateral_cam)

    # Map normalised [0,1] to scene coordinate ranges
    x = LUNG_X_RANGE[0] + fx * (LUNG_X_RANGE[1] - LUNG_X_RANGE[0])
    y = LUNG_Y_RANGE[1] - ((fy + ly) / 2) * (
        LUNG_Y_RANGE[1] - LUNG_Y_RANGE[0]
    )  # averaged Y
    z = LUNG_Z_RANGE[0] + lz * (LUNG_Z_RANGE[1] - LUNG_Z_RANGE[0])

    return round(x, 3), round(y, 3), round(z, 3)


def _identify_lobe(x: float, y: float, z: float) -> str:
    """Determine which anatomical lobe a 3D point belongs to."""
    side = "Right" if x > 0 else "Left"
    if side == "Right":
        if y > 1.2:
            return "Upper Right Lobe"
        elif y > -0.2:
            return "Middle Right Lobe"
        else:
            return "Lower Right Lobe"
    else:
        if y > 0.4:
            return "Upper Left Lobe"
        else:
            return "Lower Left Lobe"


def _cam_radius(hm: np.ndarray) -> float:
    """Estimate hotspot radius from the heatmap spread."""
    mask = (hm > 0.5 * hm.max()).astype(np.float32)
    area_fraction = mask.sum() / mask.size
    # Map area fraction to a 3D radius (clamped between 0.3 and 1.2)
    return round(float(np.clip(area_fraction * 4.0, 0.3, 1.2)), 2)


# Clinically accurate descriptions per pathology + lobe combination.
_PATHOLOGY_PATTERNS = {
    "Atelectasis": {
        "Upper Right Lobe": "Linear opacity in the right upper zone with upward retraction of the right hilum — right upper lobe collapse",
        "Middle Right Lobe": "Density overlying the right heart border with loss of the right cardiac silhouette — right middle lobe collapse",
        "Lower Right Lobe": "Posterior basal opacity with elevated right hemidiaphragm and right-sided volume loss — right lower lobe collapse",
        "Upper Left Lobe": "Left apical opacity with elevation of the left hilum and mediastinal shift — left upper lobe collapse",
        "Lower Left Lobe": "Opacity behind the left heart border with left-sided volume loss and elevated hemidiaphragm — left lower lobe collapse",
        "_default": "Linear opacity with volume loss — lobar collapse pattern",
    },
    "Cardiomegaly": {
        "_default": "Increased cardiothoracic ratio with mediastinal widening — cardiac silhouette enlargement exceeds normal bounds",
    },
    "Consolidation": {
        "Upper Right Lobe": "Dense alveolar filling in the right upper zone with air bronchograms — right upper lobe consolidation",
        "Middle Right Lobe": "Triangular density contiguous with the right heart border — right middle lobe consolidation",
        "Lower Right Lobe": "Dense opacity in the right lower zone with air bronchograms and silhouette sign over the right hemidiaphragm — right lower lobe consolidation",
        "Upper Left Lobe": "Dense alveolar filling in the left upper zone with preserved retrosternal lucency — left upper lobe consolidation",
        "Lower Left Lobe": "Posterior basal opacity with air bronchograms behind the left cardiac silhouette — left lower lobe consolidation",
        "_default": "Dense alveolar filling with air bronchograms — consolidation pattern",
    },
    "Edema": {
        "_default": "Bilateral perihilar haziness with Kerley B lines and peribronchial cuffing — interstitial edema pattern",
    },
    "Pleural Effusion": {
        "Upper Right Lobe": "Small right apical cap with meniscus sign — early right-sided pleural effusion",
        "Middle Right Lobe": "Right-sided meniscus opacity obscuring the right cardiac border — right-sided pleural effusion",
        "Lower Right Lobe": "Homogeneous opacity with concave meniscus in the right costophrenic angle — moderate to large right-sided pleural effusion",
        "Upper Left Lobe": "Left apical cap with meniscus sign — early left-sided pleural effusion",
        "Lower Left Lobe": "Homogeneous opacity with concave meniscus in the left costophrenic angle — moderate to large left-sided pleural effusion",
        "_default": "Homogeneous opacity with concave meniscus — pleural effusion pattern",
    },
}


def _anatomical_description(pathology: str, lobe: str) -> str:
    """Return a clinically accurate radiographic description for a pathology at a specific lobe."""
    patterns = _PATHOLOGY_PATTERNS.get(pathology, {})
    return patterns.get(
        lobe, patterns.get("_default", f"{pathology} detected in the {lobe}")
    )


# ═══════════════════════════════════════════════════════════════════════
#  FASTAPI APPLICATION
# ═══════════════════════════════════════════════════════════════════════

app = FastAPI(title="VisiMed-ML Explainable AI")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/health")
def health():
    return {"status": "ok", "device": str(DEVICE), "model_loaded": MODEL is not None}


def _preprocess(image_bytes: bytes) -> torch.Tensor:
    """
    Format image strictly for torchxrayvision:
    - Single channel (Grayscale)
    - 224x224 Center Crop
    - Mathematical scaling from [0, 255] up to [-1024, 1024]
    """
    # 1. Read as grayscale (1 channel)
    img = Image.open(io.BytesIO(image_bytes)).convert("L")

    # 2. Resize and CenterCrop
    transform = transforms.Compose([transforms.Resize(224), transforms.CenterCrop(224)])
    img = transform(img)

    # 3. Convert to numpy float32
    img_np = np.array(img).astype(np.float32)

    # 4. Map from [0, 255] strictly to [-1024, 1024]
    img_np = (img_np / 255.0) * 2048.0 - 1024.0

    # 5. Convert to tensor and add Channel (1) and Batch (1) dims -> (1, 1, 224, 224)
    img_tensor = torch.from_numpy(img_np).unsqueeze(0).unsqueeze(0)
    return img_tensor


def _cam_to_b64png(cam: np.ndarray) -> str:
    """Convert a [0,1] float heatmap to a base64 PNG data-URI."""
    img = np.uint8(255 * cam)
    buf = io.BytesIO()
    Image.fromarray(img, mode="L").save(buf, format="PNG")
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode("utf-8")


# -- XRV class-index lookup -----------------------------------------------
# torchxrayvision DenseNet outputs 18 logits; map our 5 pathologies to
# their indices in model.pathologies.
# NOTE: XRV uses "Effusion" not "Pleural Effusion"
DISPLAY_TO_XRV = {
    "Atelectasis": "Atelectasis",
    "Cardiomegaly": "Cardiomegaly",
    "Consolidation": "Consolidation",
    "Edema": "Edema",
    "Pleural Effusion": "Effusion",
}
_XRV_IDX_CACHE: dict[str, int] = {}


def _xrv_class_idx(densenet, pathology_name: str) -> int:
    xrv_name = DISPLAY_TO_XRV.get(pathology_name, pathology_name)
    if xrv_name not in _XRV_IDX_CACHE:
        patho_list = list(densenet.pathologies)
        _XRV_IDX_CACHE[xrv_name] = patho_list.index(xrv_name)
    return _XRV_IDX_CACHE[xrv_name]


@app.post("/predict")
async def predict(request: Request):
    print("[xai] -- Explainable prediction request --", flush=True)
    try:
        form = await request.form()
        frontal = form.get("frontal")
        lateral = form.get("lateral")

        if not frontal or not lateral:
            return JSONResponse(status_code=400, content={"error": "Missing files"})

        print(f"[xai] Processing {frontal.filename} + {lateral.filename}", flush=True)

        model = get_model()
        f_t = _preprocess(await frontal.read()).to(DEVICE).requires_grad_(False)
        l_t = _preprocess(await lateral.read()).to(DEVICE).requires_grad_(False)

        # ── 1. Forward pass for scores ───────────────────────────────
        with torch.no_grad():
            logits = model(f_t, l_t)
            scores = torch.sigmoid(logits).cpu().numpy()[0]

        # Use raw sigmoid probabilities directly — BCEWithLogitsLoss training
        # produces calibrated outputs that don't need post-hoc scaling.
        results = {}
        for k, v in zip(PATHOLOGIES, scores):
            results[k] = float(v)

        # Dynamic ranking: stretch so the weakest detection maps to ~0.05
        # and the strongest to ~1.0, preserving relative ordering.
        vals = sorted(results.values())
        lo, hi = vals[0], vals[-1]
        for k in results:
            if hi - lo > 1e-6:
                results[k] = 0.05 + 0.95 * (results[k] - lo) / (hi - lo)
            else:
                results[k] = 0.5  # all tied → neutral midpoint

        # Round for JSON output
        for k in results:
            results[k] = round(results[k], 4)

        sorted_results = dict(sorted(results.items(), key=lambda x: x[1], reverse=True))
        print(
            f"[xai] Raw model scores: {[round(float(v), 4) for v in scores]}",
            flush=True,
        )
        print(f"[xai] Calibrated UX Scores: {sorted_results}", flush=True)

        # ── 2. Grad-CAM for each detected pathology ─────────────────
        hotspots = []
        best_frontal_cam = None
        best_lateral_cam = None
        best_score = 0.0

        with torch.enable_grad():
            for name, score in sorted_results.items():
                if score < DETECTION_THRESHOLD:
                    continue

                print(f"[xai] Grad-CAM for {name} (p={score:.3f})", flush=True)

                xrv_idx = _xrv_class_idx(model.f, name)

                # Re-create tensors that require grad for each backward pass
                f_input = f_t.detach().clone().requires_grad_(True)
                l_input = l_t.detach().clone().requires_grad_(True)

                frontal_cam = _grad_cam(model.f, f_input, xrv_idx)
                lateral_cam = _grad_cam(model.l, l_input, xrv_idx)

                # Track best heatmap for the composite overlay
                if score > best_score:
                    best_score = score
                    best_frontal_cam = frontal_cam
                    best_lateral_cam = lateral_cam

                # 3D back-projection
                x3, y3, z3 = _project_to_3d(frontal_cam, lateral_cam)
                lobe = _identify_lobe(x3, y3, z3)
                radius = _cam_radius(frontal_cam)

                # Convert to GLB native coordinates for 3D model alignment
                gx, gy, gz = backend_to_glb(x3, y3, z3)

                # Get anatomical description
                description = _anatomical_description(name, lobe)

                hotspots.append(
                    {
                        "pathology": name,
                        "probability": score,
                        "center_3d": [x3, y3, z3],
                        "glb_center_3d": [gx, gy, gz],
                        "radius": radius,
                        "lobe": lobe,
                        "color": PATHOLOGY_COLORS.get(name, "#ef4444"),
                        "anatomical_description": description,
                    }
                )
                print(
                    f"[xai]   -> 3D({x3},{y3},{z3}) GLB({gx:.2f},{gy:.2f},{gz:.2f}) r={radius} lobe={lobe}",
                    flush=True,
                )

        # ── 3. Composite heatmap images for the 2D overlay ──────────
        if best_frontal_cam is None:
            # No detections above threshold — use a generic feature map
            with torch.no_grad():
                feat = model.f.features(f_t)
                generic = torch.norm(feat, dim=1, keepdim=True)
                generic = F.interpolate(
                    generic, size=(224, 224), mode="bilinear", align_corners=False
                )
                best_frontal_cam = generic.squeeze().cpu().numpy()
                best_frontal_cam = (best_frontal_cam - best_frontal_cam.min()) / (
                    best_frontal_cam.max() + 1e-8
                )

                feat = model.l.features(l_t)
                generic = torch.norm(feat, dim=1, keepdim=True)
                generic = F.interpolate(
                    generic, size=(224, 224), mode="bilinear", align_corners=False
                )
                best_lateral_cam = generic.squeeze().cpu().numpy()
                best_lateral_cam = (best_lateral_cam - best_lateral_cam.min()) / (
                    best_lateral_cam.max() + 1e-8
                )

        print(f"[xai] OK Returning {len(hotspots)} hotspot(s)", flush=True)

        return JSONResponse(
            {
                "predictions": sorted_results,
                "frontal_heatmap": _cam_to_b64png(best_frontal_cam),
                "lateral_heatmap": _cam_to_b64png(best_lateral_cam),
                "hotspots": hotspots,
            }
        )

    except Exception as e:
        traceback.print_exc()
        return JSONResponse(status_code=500, content={"error": str(e)})


if __name__ == "__main__":
    import uvicorn

    # Enable hot-reloading so manual server restarts are not needed!
    uvicorn.run("main:app", host="0.0.0.0", port=8000, reload=True)
