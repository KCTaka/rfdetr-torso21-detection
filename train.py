# As per the provided guide, training an ultra-lightweight RT/RF-DETR backbone
import os
from ultralytics import RTDETR

def main():
    print("Loading pre-trained lightweight RT-DETR backbone...")
    model = RTDETR("rtdetr-l.pt")
    
    print("Starting training on custom Soccer dataset...")
    results = model.train(
        data="dataset.yaml", 
        epochs=100,          # Solid baseline for convergence
        imgsz=640,           # Matches the TORSO-21 resolution perfectly
        batch=32,            # Adjust based on Cloud GPU VRAM
        device=0,            # Target your cloud CUDA core
        half=True            # Mixed precision for optimized speed
    )
    print("Training complete!")

if __name__ == "__main__":
    main()
