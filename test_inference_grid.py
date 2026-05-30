import os
import glob
import random
import cv2
import matplotlib.pyplot as plt
from ultralytics import RTDETR

def find_latest_weights():
    # Find the latest last.pt from all train runs
    weight_files = glob.glob('runs/detect/train*/weights/last.pt')
    if not weight_files:
        return None
    weight_files.sort(key=os.path.getmtime)
    return weight_files[-1]

def main():
    print("Looking for trained weights...")
    latest_weights = find_latest_weights()
    
    if not latest_weights:
        print("Could not find 'last.pt'. Wait for at least 1 epoch to complete!")
        return
        
    print(f"Loading model with weights: {latest_weights}")
    model = RTDETR(latest_weights)
    
    test_dir = "dataset/test"
    valid_exts = ('.png', '.jpg', '.jpeg')
    test_images = [f for f in os.listdir(test_dir) if f.lower().endswith(valid_exts)]
    
    if not test_images:
        print(f"No images found in {test_dir}.")
        return
        
    # We will create a 3x3 grid (9 images max)
    grid_size = 9
    num_images = min(grid_size, len(test_images))
    sample_images = random.sample(test_images, num_images)
    
    print(f"Selected {num_images} random images. Running inference...")
    
    # Create the matplot figure
    fig, axes = plt.subplots(3, 3, figsize=(16, 16))
    axes = axes.flatten()
    
    for i, img_name in enumerate(sample_images):
        img_path = os.path.join(test_dir, img_name)
        
        # Run prediction
        # verbose=False keeps the console clean for multiple images
        results = model.predict(source=img_path, conf=0.25, verbose=False)
        
        # results[0].plot() gives us the annotated image as a BGR numpy array
        annotated_bgr = results[0].plot()
        annotated_rgb = cv2.cvtColor(annotated_bgr, cv2.COLOR_BGR2RGB)
        
        axes[i].imshow(annotated_rgb)
        axes[i].axis('off')
        axes[i].set_title(img_name, fontsize=10)
        
    # Turn off any remaining empty subplots if we had fewer than 9 images
    for j in range(num_images, grid_size):
        axes[j].axis('off')
        
    plt.tight_layout()
    output_filename = "sample_grid_predictions.jpg"
    plt.savefig(output_filename, dpi=150, bbox_inches='tight')
    
    print(f"\nSuccess! Plotted a grid of predictions and saved to: /workspace/{output_filename}")

if __name__ == "__main__":
    main()
