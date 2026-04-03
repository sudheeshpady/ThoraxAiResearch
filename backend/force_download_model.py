"""
Downloads the torchxrayvision DensNet-121 weights to the correct location
that torchxrayvision expects: ~/.torchxrayvision/models_data/
"""
import os
import requests
from tqdm import tqdm

WEIGHTS_URL = "https://github.com/mlmed/torchxrayvision/releases/download/v1/nih-pc-chex-mimic_ch-google-openi-kaggle-densenet121-d121-tw-lr001-rot45-tr15-sc15-seed0-best.pt"
TARGET_DIR = os.path.expanduser("~/.torchxrayvision/models_data")
TARGET_FILE = os.path.join(TARGET_DIR, os.path.basename(WEIGHTS_URL))

os.makedirs(TARGET_DIR, exist_ok=True)

# Delete corrupted file if present
if os.path.exists(TARGET_FILE):
    size = os.path.getsize(TARGET_FILE)
    print(f"Existing file size: {size / 1024 / 1024:.1f} MB — deleting and re-downloading...")
    os.remove(TARGET_FILE)

print(f"Downloading to: {TARGET_FILE}")
response = requests.get(WEIGHTS_URL, stream=True)
total = int(response.headers.get("content-length", 0))

with open(TARGET_FILE, "wb") as f, tqdm(total=total, unit="iB", unit_scale=True, desc="DenseNet weights") as bar:
    for chunk in response.iter_content(1024 * 1024):
        f.write(chunk)
        bar.update(len(chunk))

final_size = os.path.getsize(TARGET_FILE)
print(f"Done! File size: {final_size / 1024 / 1024:.1f} MB at {TARGET_FILE}")
