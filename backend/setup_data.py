import os
import subprocess
import shutil
import sys

def main():
    print("--- VisiMed-ML Data Setup ---")
    
    # 1. Ensure env variables are present
    if not os.environ.get('KAGGLE_USERNAME') or not os.environ.get('KAGGLE_KEY'):
        print("ERROR: Please set KAGGLE_USERNAME and KAGGLE_KEY environment variables.")
        return

    # 2. Check disk space
    total, used, free = shutil.disk_usage(".")
    free_gb = free // (2**30)
    print(f"Free space available: {free_gb} GB")
    if free_gb < 15:
        print("WARNING: Less than 15 GB of free space. The dataset is ~11GB, so you might run out of space.")
    else:
        print("Disk space check passed.")
    
    # 3. Check if Kaggle CLI works
    dataset = "ashery/chexpert"
    print(f"\nStarting download of {dataset} using Kaggle CLI...")
    print("This may take 1-2 hours depending on your 15Mbps bandwidth.")
    
    # Using kaggle CLI since python -m kaggle doesn't work for newer kaggle versions.
    kaggle_cmd = ["kaggle", "datasets", "download", "-d", dataset, "--unzip"]
    
    try:
        # We run this will full stdout and stderr buffering printed natively
        # so you will see the tqdm progress bar.
        proc = subprocess.run(kaggle_cmd)
        if proc.returncode == 0:
            print("\nDownload and extraction complete!")
        else:
            print(f"\nFailed with return code {proc.returncode}")
    except Exception as e:
        print(f"\nFailed to download dataset. Error: {e}")

if __name__ == "__main__":
    main()
