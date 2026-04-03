import torch
import torch.nn as nn
import torchxrayvision as xrv

class MultiViewModel(nn.Module):
    """
    Dual-Stream Neural Network combining Frontal and Lateral Thoracic X-Ray views.
    We leverage pre-trained DenseNet-121 from `torchxrayvision` for feature extraction.
    """
    def __init__(self, num_classes=5):
        super(MultiViewModel, self).__init__()
        
        # Load two standard streams from torchxrayvision
        # We use the all-121 weights which are trained on multiple large X-Ray datasets including CheXpert
        print("Loading base Frontal model...")
        self.stream_frontal = xrv.models.DenseNet(weights="all")
        print("Loading base Lateral model...")
        self.stream_lateral = xrv.models.DenseNet(weights="all")
        
        # Extract the num of features output from DenseNet (usually 1024 or 18 flattened depending on where we cut)
        # torchxrayvision models output their pathologies directly (e.g. 18 classes). 
        # For a "Late Fusion" model, we can concatenate the logits/features and pass them to a new head.
        
        # We will freeze the base models to save GPU memory on a 4GB RTX 3050, allowing evaluation to run within budget.
        for param in self.stream_frontal.parameters():
            param.requires_grad = False
        for param in self.stream_lateral.parameters():
            param.requires_grad = False
            
        # The base output layer is 18 classes (xrv.models.DenseNet(weights='all').pathologies)
        # Late Fusion layer: takes 18 features from frontal + 18 from lateral = 36 features
        self.fusion = nn.Linear(36, num_classes)
        
        # For our 5 target respiratory diseases. We'll pick:
        # [Atelectasis, Cardiomegaly, Consolidation, Edema, Pleural Effusion]
        # In actual training, we'd train just this fusion layer.
        
    def forward(self, x_frontal, x_lateral):
        """
        Input expected shape: (Batch, 1, 224, 224)
        """
        # Forward pass through each stream
        f_frontal = self.stream_frontal(x_frontal) # shape: (B, 18)
        f_lateral = self.stream_lateral(x_lateral) # shape: (B, 18)
        
        # Concatenate features
        f_concat = torch.cat((f_frontal, f_lateral), dim=1) # shape: (B, 36)
        
        # Classification head
        logits = self.fusion(f_concat)
        
        # Sigmoid for multi-label classification
        output = torch.sigmoid(logits)
        
        return output

# Test initialization if run standalone
if __name__ == "__main__":
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")
    
    model = MultiViewModel(num_classes=5).to(device)
    model.eval() # Hardcode eval mode for memory
    
    # Dummy tensors
    dummy_f = torch.randn(1, 1, 224, 224).to(device)
    dummy_l = torch.randn(1, 1, 224, 224).to(device)
    
    with torch.no_grad():
        out = model(dummy_f, dummy_l)
        print("Dummy output shape:", out.shape)
        print("Model uses Late Fusion with concatenated logits!")
