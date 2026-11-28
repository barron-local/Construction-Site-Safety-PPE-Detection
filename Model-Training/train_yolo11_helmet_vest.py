"""
Fine-tuning Script: Train YOLO11m / YOLO11x Specialized on Helmet & Vest Only.
Produces the highest accuracy PPE model in 2026.
"""

import os
from ultralytics import YOLO
import torch

def train():
    device = 0 if torch.cuda.is_available() else 'cpu'
    print(f"[+] Starting YOLO11 Fine-Tuning on Device: {device}")
    
    yaml_path = os.path.abspath('Model-Training/Dataset_Helmet_Vest_Only/dataset.yaml')
    if not os.path.exists(yaml_path):
        print(f"Dataset config not found at {yaml_path}. Please run prepare_helmet_vest_dataset.py first.")
        return

    # Base model: YOLO11m (Medium - Best balance of SOTA accuracy and realtime speed)
    # Can also use 'yolo11x.pt' if using high-end GPU with 16GB+ VRAM
    base_model = 'yolo11m.pt'
    model = YOLO(base_model)
    
    output_project = os.path.abspath('Model-Training/Outputs/runs/detect')
    exp_name = 'yolo11m_ppe_helmet_vest_sota'
    
    # Recommended Hyperparameters for SOTA Convergence:
    # imgsz=800 for high-detail helmets & vests at distance
    # epochs=80 to 100 with EarlyStopping patience=15
    model.train(
        data=yaml_path,
        epochs=80,
        imgsz=800,
        batch=16 if torch.cuda.is_available() else 4,
        device=device,
        project=output_project,
        name=exp_name,
        patience=15,
        save=True,
        save_period=10,
        workers=4 if torch.cuda.is_available() else 0,
        exist_ok=True,
        pretrained=True,
        optimizer='auto',
        verbose=True
    )
    print(f"[+] Training completed! Best model saved to: {os.path.join(output_project, exp_name, 'weights', 'best.pt')}")

if __name__ == '__main__':
    train()
