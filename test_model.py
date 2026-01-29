"""
Test the trained AlexNet model on a custom image
Usage: python test_model.py <path_to_image>
Example: python test_model.py my_digit.png
"""
import torch
import torch.nn as nn
from PIL import Image
import torchvision.transforms as transforms
import sys
import numpy as np

# Define the AlexNet architecture (same as training)
class AlexNet(nn.Module):
    def __init__(self, num=10):
        super(AlexNet, self).__init__()
        self.feature = nn.Sequential(
            nn.Conv2d(1, 256, kernel_size=5, stride=1, padding=2),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=3, stride=2),
            nn.Conv2d(256, 384, kernel_size=3, stride=1, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(384, 384, kernel_size=3, stride=1, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(384, 256, kernel_size=3, stride=1, padding=1),
            nn.ReLU(inplace=True)
        )
        self.classifier = nn.Sequential(
            nn.Dropout(),
            nn.Linear(256*13*13, 2048),
            nn.ReLU(inplace=True),
            nn.Dropout(),
            nn.Linear(2048, 1024),
            nn.ReLU(inplace=True),
            nn.Linear(1024, num)
        )

    def forward(self, x):
        x = self.feature(x)
        x = x.view(-1, 256*13*13)
        x = self.classifier(x)
        return x


def load_and_preprocess_image(image_path):
    """Load and preprocess an image for MNIST model"""
    # Open image and convert to grayscale
    img = Image.open(image_path).convert('L')
    
    # Resize to 28x28 (MNIST size)
    img = img.resize((28, 28))
    
    # Transform to tensor and normalize
    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.5,), (0.5,))
    ])
    
    img_tensor = transform(img)
    
    # Add batch dimension
    img_tensor = img_tensor.unsqueeze(0)
    
    return img_tensor


def predict(model, image_tensor, device):
    """Make prediction on the image"""
    model.eval()
    
    with torch.no_grad():
        image_tensor = image_tensor.to(device)
        output = model(image_tensor)
        
        # Get prediction
        probabilities = torch.nn.functional.softmax(output, dim=1)
        predicted_class = output.argmax(dim=1).item()
        confidence = probabilities[0][predicted_class].item()
    
    return predicted_class, confidence, probabilities[0]


def main():
    # Check if image path is provided
    if len(sys.argv) < 2:
        print("Usage: python test_model.py <path_to_image>")
        print("Example: python test_model.py test_digit.png")
        sys.exit(1)
    
    image_path = sys.argv[1]
    model_path = 'alexnet_mnist.pth'
    
    # Set device
    device = torch.device("mps") if torch.backends.mps.is_available() else torch.device("cpu")
    print(f"Using device: {device}")
    
    # Load model
    print(f"Loading model from {model_path}...")
    model = AlexNet()
    model.load_state_dict(torch.load(model_path, map_location=device))
    model = model.to(device)
    print("Model loaded successfully!")
    
    # Load and preprocess image
    print(f"\nLoading image from {image_path}...")
    try:
        img_tensor = load_and_preprocess_image(image_path)
        print("Image loaded and preprocessed!")
    except Exception as e:
        print(f"Error loading image: {e}")
        sys.exit(1)
    
    # Make prediction
    print("\nMaking prediction...")
    predicted_class, confidence, all_probs = predict(model, img_tensor, device)
    
    # Display results
    print(f"\n{'='*50}")
    print(f"PREDICTION RESULTS")
    print(f"{'='*50}")
    print(f"Predicted Digit: {predicted_class}")
    print(f"Confidence: {confidence*100:.2f}%")
    print(f"\nAll class probabilities:")
    for i, prob in enumerate(all_probs):
        print(f"  Digit {i}: {prob.item()*100:.2f}%")
    print(f"{'='*50}")


if __name__ == "__main__":
    main()
