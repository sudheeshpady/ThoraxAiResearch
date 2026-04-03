import json
import requests
import sys

def main():
    print("Loading filtered_pairs.json...")
    with open("filtered_pairs.json", "r") as f:
        pairs = json.load(f)
        
    if len(pairs) == 0:
        print("No pairs found.")
        sys.exit(1)
        
    # Take the first pair
    test_pair = pairs[0]
    print(f"Testing with Patient {test_pair['patient']}, Study {test_pair['study']}")
    
    f_path = test_pair['frontal_path'].replace("CheXpert-v1.0-small/", "")
    l_path = test_pair['lateral_path'].replace("CheXpert-v1.0-small/", "")
    
    print(f"Frontal: {f_path}")
    print(f"Lateral: {l_path}")
    
    url = "http://localhost:8000/predict"
    
    try:
        with open(f_path, 'rb') as f_img, open(l_path, 'rb') as l_img:
            files = {
                'frontal': (f_path, f_img, 'image/jpeg'),
                'lateral': (l_path, l_img, 'image/jpeg')
            }
            print("Sending POST request to FastAPI...")
            resp = requests.post(url, files=files)
            
        print(f"Status: {resp.status_code}")
        print("Response:")
        print(json.dumps(resp.json(), indent=2))
        
        if resp.status_code == 200:
            print("TEST PASSED: The multi-view fusion pipeline works!")
        else:
            print("TEST FAILED")
            
    except Exception as e:
        print(f"Error connecting to API: {e}")

if __name__ == "__main__":
    main()
