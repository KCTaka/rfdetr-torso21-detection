import os
import glob
from ultralytics import RTDETR

def find_latest_weights():
    """Finds the most recent weights saved by Ultralytics."""
    # Ultralytics usually saves to runs/detect/train*/weights/last.pt
    weight_files = glob.glob('runs/detect/train*/weights/last.pt')
    if not weight_files:
        return None
    # Sort by modification time to get the latest
    weight_files.sort(key=os.path.getmtime)
    return weight_files[-1]

def main():
    print("Looking for partially trained weights...")
    latest_weights = find_latest_weights()
    
    if not latest_weights:
        print("Could not find 'last.pt'. Training might not have finished the first epoch yet.")
        print("Wait for at least 1 epoch to complete before checking performance!")
        return
        
    print(f"Found weights at: {latest_weights}")
    model = RTDETR(latest_weights)
    
    test_dir = "dataset/test"
    test_images = [f for f in os.listdir(test_dir) if f.endswith(('.png', '.jpg', '.jpeg'))]
    
    if not test_images:
        print("No test images found in the dataset/test directory.")
        return
        
    # Pick a sample image to test
    sample_img_path = os.path.join(test_dir, test_images[0])
    print(f"Running inference on {sample_img_path}...")
    
    # Run prediction
    results = model.predict(source=sample_img_path, conf=0.25) # 0.25 confidence threshold
    
    # Save the output image with drawn bounding boxes
    output_filename = "sample_prediction.jpg"
    for r in results:
        r.save(filename=output_filename)
        
    print(f"\nSuccess! The prediction result has been saved to: /workspace/{output_filename}")
    print("You can open this image in VS Code to see the predicted labels and boxes.")

if __name__ == "__main__":
    main()
