import os
import csv
import json
import requests
from collections import defaultdict

# The 5 pathologies we care about mapping to their CSV column indices
TARGETS = {
    "Atelectasis": 13,
    "Cardiomegaly": 7,
    "Consolidation": 11,
    "Edema": 10,
    "Pleural Effusion": 15
}

API_URL = "http://localhost:8000/predict"
CSV_PATH = "valid.csv"
DATA_DIR = "."  # The CSV paths look like CheXpert-v1.0-small/valid/...

def run_validation():
    print(f"Loading {CSV_PATH}...")
    
    # Group images by patient and study
    studies = defaultdict(lambda: {"frontal": None, "lateral": None, "labels": {}})
    
    with open(CSV_PATH, 'r') as f:
        reader = csv.reader(f)
        header = next(reader)
        
        for row in reader:
            if len(row) < 16: continue
                
            path = row[0]
            # The CSV paths look like CheXpert-v1.0-small/valid/... 
            # but locally the folder is just valid/
            local_path = path.replace("CheXpert-v1.0-small/", "")
            
            parts = path.split('/')
            if len(parts) >= 4:
                patient_id = parts[2]
                study_id = parts[3]
                key = f"{patient_id}_{study_id}"
                
                view_type = row[3] # Frontal or Lateral
                if view_type == "Frontal" and not studies[key]["frontal"]:
                    studies[key]["frontal"] = os.path.join(DATA_DIR, local_path)
                elif view_type == "Lateral" and not studies[key]["lateral"]:
                    studies[key]["lateral"] = os.path.join(DATA_DIR, local_path)
                
                # Store labels from the first row we see for this study
                if not studies[key]["labels"]:
                    for pat_name, col_idx in TARGETS.items():
                        val = row[col_idx]
                        studies[key]["labels"][pat_name] = float(val) if val else 0.0

    # Filter to only studies with BOTH views
    paired_studies = {k: v for k, v in studies.items() if v["frontal"] and v["lateral"]}
    print(f"Found {len(paired_studies)} studies with paired Frontal & Lateral views in the validation set.")
    
    results = []
    
    # Limit to first 10 for a fast sanity check, user can scale up
    i = 0
    max_tests = 10
    
    for key, data in paired_studies.items():
        if i >= max_tests: break
        
        print(f"\n[{i+1}/{max_tests}] Testing Patient Study: {key}")
        frontal_path = data["frontal"]
        lateral_path = data["lateral"]
        
        if not os.path.exists(frontal_path) or not os.path.exists(lateral_path):
            print(f"  Warning: Images not found locally for {key}: {frontal_path}")
            continue
            
        try:
            with open(frontal_path, 'rb') as f1, open(lateral_path, 'rb') as l1:
                files = {
                    'frontal': ('frontal.jpg', f1, 'image/jpeg'),
                    'lateral': ('lateral.jpg', l1, 'image/jpeg')
                }
                response = requests.post(API_URL, files=files)
                res_json = response.json()
        except Exception as e:
            print(f"  API Error for {key}: {e}")
            continue
            
        if "predictions" not in res_json:
            print(f"  API Error for {key}: {res_json}")
            continue
            
        preds = res_json["predictions"]
        labels = data["labels"]
        
        print(f"{'Pathology':<20} | {'Ground Truth':<15} | {'Model Pred':<15} | {'Match?'}")
        print("-" * 65)
        
        for path_name in TARGETS.keys():
            gt = labels[path_name]
            pred = preds.get(path_name, 0.0)
            
            # Simple heuristic: pred > 0.5 is positive, else negative
            is_match = (gt == 1.0 and pred > 0.5) or (gt == 0.0 and pred <= 0.5)
            match_str = "[YES]" if is_match else "[NO]"
            
            print(f"{path_name:<20} | {gt:<15} | {pred:.4f}{' ':>9} | {match_str}")
        
        i += 1
        
if __name__ == "__main__":
    run_validation()
