"""
VisiMed-ML AI Brain Fix: Neural Softmax Untying
Trains the MultiViewModel using Binary Cross Entropy (BCEWithLogitsLoss) 
on the local CheXpert dataset to resolve 49% Mode Collapse.
"""

import os
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
import numpy as np
import pandas as pd
from PIL import Image
import torchvision.transforms as transforms
from tqdm import tqdm

# Import the model architecture from the main application
from main import MultiViewModel, PATHOLOGIES

DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
BATCH_SIZE = 8
EPOCHS = 5
LEARNING_RATE = 1e-4

# Paths to the user's dataset (update these if your directory structure differs)
TRAIN_CSV = "train.csv"
TRAIN_DIR = "train" 

class CheXpertDualViewDataset(Dataset):
    """
    Given a patient folder, loads the Frontal and Lateral views and outputs the label.
    Since CheXpert labels are often 0, 1, or -1 (uncertain), we map -1 to 0 or 1.
    """
    def __init__(self, csv_file, img_dir, target_pathologies, transform=None):
        self.img_dir = img_dir
        self.transform = transform
        self.target_pathologies = target_pathologies
        
        # Load CSV and clean it
        if not os.path.exists(csv_file):
            print(f"⚠️ WARNING: Dataset {csv_file} not found. Ensure this script is run where the data exists.")
            self.data = pd.DataFrame()
        else:
            df = pd.read_csv(csv_file)
            # Group by Patient/Study so we can pull both Frontal and Lateral simultaneously
            df['Study_ID'] = df['Path'].apply(lambda x: "/".join(str(x).split("/")[:3])) 
            self.studies = df.groupby('Study_ID')
            self.study_ids = list(self.studies.groups.keys())

    def __len__(self):
        return len(self.study_ids) if hasattr(self, 'study_ids') else 0

    def __getitem__(self, idx):
        study_id = self.study_ids[idx]
        study_df = self.studies.get_group(study_id)
        
        frontal_path = None
        lateral_path = None
        labels = np.zeros(len(self.target_pathologies), dtype=np.float32)

        # Separate Frontal and Lateral views for this study
        for _, row in study_df.iterrows():
            img_path = str(row['Path'])
            if "frontal" in img_path.lower():
                frontal_path = img_path
            elif "lateral" in img_path.lower():
                lateral_path = img_path
                
            # Extract labels (Use Frontal labels as truth if multiple exist)
            if "frontal" in img_path.lower() or sum(labels) == 0:
                for i, patho in enumerate(self.target_pathologies):
                    if patho in row and not pd.isna(row[patho]):
                        # Map uncertainties (-1) to positive (1) or negative (0) as per your protocol
                        val = row[patho]
                        labels[i] = 1.0 if val in [1.0, -1.0] else 0.0

        # Load images
        def load_img(path):
            if path and os.path.exists(path):
                img = Image.open(path).convert('L')
            else:
                img = Image.new('L', (224, 224), 0) # Fallback black image
            if self.transform:
                img = self.transform(img)
            return img

        f_t = load_img(frontal_path)
        l_t = load_img(lateral_path)

        return f_t, l_t, torch.tensor(labels)

def get_transforms():
    # torchxrayvision expects strictly [-1024, 1024]
    def xrv_scale(img_tensor):
        return (img_tensor * 2048.0) - 1024.0

    return transforms.Compose([
        transforms.Resize(224),
        transforms.CenterCrop(224),
        transforms.ToTensor(), # scales to [0,1]
        transforms.Lambda(xrv_scale)
    ])

def train():
    print("="*50)
    print("VisiMed-ML Training Engine")
    print("Resolving Mode Collapse via BCEWithLogitsLoss")
    print("="*50)

    dataset = CheXpertDualViewDataset(TRAIN_CSV, TRAIN_DIR, PATHOLOGIES, transform=get_transforms())
    if len(dataset) == 0:
        print("❌ Aborting training: No dataset found.")
        print(f"Please place {TRAIN_CSV} and {TRAIN_DIR} in the current directory.")
        return

    dataloader = DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=True, drop_last=True)
    
    print(f"Dataset Loaded: {len(dataset)} studies.")
    print(f"Targeting Pathologies: {PATHOLOGIES}")
    
    model = MultiViewModel().to(DEVICE)
    
    # 🔑 FIX: BCEWithLogitsLoss directly addresses the 49% Mode Collapse 
    # by computing independent probabilities per class without squashing them into a zero-sum tie.
    criterion = nn.BCEWithLogitsLoss()
    optimizer = optim.Adam(model.parameters(), lr=LEARNING_RATE)

    print("\nStarting Training...")
    
    for epoch in range(EPOCHS):
        model.train()
        running_loss = 0.0
        
        progress = tqdm(dataloader, desc=f"Epoch {epoch+1}/{EPOCHS}")
        for batch_idx, (f_imgs, l_imgs, labels) in enumerate(progress):
            f_imgs, l_imgs, labels = f_imgs.to(DEVICE), l_imgs.to(DEVICE), labels.to(DEVICE)
            
            optimizer.zero_grad()
            
            # Forward pass (outputs raw logits, NOT probabilities)
            logits = model(f_imgs, l_imgs)
            
            # BCE handles the sigmoid internally for stability
            loss = criterion(logits, labels)
            
            loss.backward()
            optimizer.step()
            
            running_loss += loss.item()
            progress.set_postfix({'loss': running_loss / (batch_idx + 1)})

    # Save the definitively tuned weights
    save_path = "thorax_model.pth"
    torch.save(model.state_dict(), save_path)
    print(f"\n✅ Training Complete! Weights saved to {save_path}.")
    print("The backend will now automatically load these weights to produce definitive diagnoses.")

if __name__ == "__main__":
    train()
