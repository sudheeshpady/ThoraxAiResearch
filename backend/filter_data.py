import csv
import json
import os

def main():
    print("Loading train.csv...")
    csv_path = "train.csv"
    if not os.path.exists(csv_path):
        print(f"Error: {csv_path} not found.")
        return
        
    study_map = {}
    total_parsed = 0
    
    with open(csv_path, 'r', encoding='utf-8') as f:
        reader = csv.DictReader(f)
        for row in reader:
            total_parsed += 1
            path = row['Path']
            parts = path.split('/')
            if len(parts) >= 4:
                patient = parts[2]
                study = parts[3]
                view = row['Frontal/Lateral']
                
                key = (patient, study)
                if key not in study_map:
                    study_map[key] = {"frontal": None, "lateral": None}
                
                # Take the first instance of each view type for the study
                if view == 'Frontal' and study_map[key]["frontal"] is None:
                    study_map[key]["frontal"] = path
                elif view == 'Lateral' and study_map[key]["lateral"] is None:
                    study_map[key]["lateral"] = path

    print(f"Parsed {total_parsed} rows.")
    
    valid_pairs = []
    for (patient, study), views in study_map.items():
        if views["frontal"] and views["lateral"]:
            valid_pairs.append({
                "patient": patient,
                "study": study,
                "frontal_path": views["frontal"],
                "lateral_path": views["lateral"]
            })
            
    output_file = "filtered_pairs.json"
    print(f"Found {len(valid_pairs)} valid pairs.")
    print(f"Saving to {output_file}...")
    
    with open(output_file, 'w') as f:
        json.dump(valid_pairs, f, indent=4)
        
    print("Done!")

if __name__ == "__main__":
    main()
