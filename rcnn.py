import torch
import torchvision
from torchvision import transforms
import cv2
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image
import os
import sys

# --- Configuration ---
CONFIDENCE_THRESHOLD = 0.5
SAVE_DIR = "rcnn output"


# --- Load Pre-trained Mask R-CNN Model ---
model = torchvision.models.detection.maskrcnn_resnet50_fpn(pretrained=True)
model.eval()

# --- Load and Preprocess Image ---
def load_image(image_path):
    image = Image.open(image_path).convert("RGB")
    transform = transforms.ToTensor()
    return image, transform(image)

# --- Run Inference ---
def run_inference(model, image_tensor):
    with torch.no_grad():
        return model([image_tensor])[0]

#Apply Predictions
def visualize_predictions(image_pil, prediction, threshold=0.5):
    # Convert PIL to OpenCV BGR
    img = np.array(image_pil)
    img = cv2.cvtColor(img, cv2.COLOR_RGB2BGR)

    for i, score in enumerate(prediction["scores"]):
        if score.item() < threshold:
            continue

        box = prediction["boxes"][i].int().cpu().numpy()
        mask = prediction["masks"][i, 0].mul(255).byte().cpu().numpy()

        # Draw bounding box
        cv2.rectangle(img, (box[0], box[1]), (box[2], box[3]), (0, 255, 0), 2)

        # Overlay mask (green channel)
        colored_mask = np.zeros_like(img)
        colored_mask[:, :, 1] = mask
        img = cv2.addWeighted(img, 1.0, colored_mask, 0.5, 0)

    return img

# --- Main Execution ---
def main():
    # --- Accept input from user or command-line ---
    if len(sys.argv) > 1:
        image_path = sys.argv[1]
    else:
        image_path = input("Enter the path to the image: ")

    if not os.path.isfile(image_path):
        print(f"❌ File not found: {image_path}")
        return

    # Load image and run model
    image_pil, image_tensor = load_image(image_path)
    prediction = run_inference(model, image_tensor)
    result_image = visualize_predictions(image_pil, prediction, CONFIDENCE_THRESHOLD)

    # Prepare save path
    os.makedirs(SAVE_DIR, exist_ok=True)
    filename = os.path.splitext(os.path.basename(image_path))[0]
    save_path = os.path.join(SAVE_DIR, f"{filename}_detected.jpg")

    # Save result
    cv2.imwrite(save_path, result_image)
    print(f"✅ Output saved to: {save_path}")

    # Optional: display the result
    result_image_rgb = cv2.cvtColor(result_image, cv2.COLOR_BGR2RGB)
    plt.figure(figsize=(12, 8))
    plt.imshow(result_image_rgb)
    plt.axis("off")
    plt.title("Object Detection + Segmentation")
    plt.show()

if __name__ == "__main__":
    main()
