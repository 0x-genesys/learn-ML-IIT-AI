# Model Deployment Guide

## Step 1: Save Your Model (Add to Notebook)

Add this cell to the **end of your notebook** (after training):

```python
# Save the trained model
torch.save(model.state_dict(), 'alexnet_mnist.pth')
print("✓ Model saved as 'alexnet_mnist.pth'")

# Optional: Save entire model (architecture + weights)
torch.save(model, 'alexnet_mnist_full.pth')
print("✓ Full model saved as 'alexnet_mnist_full.pth'")
```

## Step 2: Test Your Model

### Method 1: Using the Test Script

```bash
python test_model.py path/to/your/image.png
```

**Example:**
```bash
python test_model.py test_digit.png
```

### Method 2: Quick Test in Python

```python
import torch
from test_model import AlexNet, load_and_preprocess_image, predict

# Load model
device = torch.device("mps") if torch.backends.mps.is_available() else torch.device("cpu")
model = AlexNet()
model.load_state_dict(torch.load('alexnet_mnist.pth', map_location=device))
model = model.to(device)

# Test on image
img_tensor = load_and_preprocess_image('your_image.png')
predicted_class, confidence, _ = predict(model, img_tensor, device)
print(f"Predicted: {predicted_class} (confidence: {confidence*100:.2f}%)")
```

## What You Need

1. **An image file** of a handwritten digit (any format: PNG, JPG, etc.)
   - The script will automatically resize it to 28x28 pixels
   - Best results with white digit on black background (MNIST style)

2. **The saved model file**: `alexnet_mnist.pth`

## Image Requirements

- **Background**: Dark/black background works best
- **Digit**: Light/white color
- **Format**: Any common format (PNG, JPG, etc.)
- The script handles resizing automatically!

## Example Workflow

1. **Train** your model in the notebook
2. **Save** the model using the code above
3. **Draw** a digit (or download a test image)
4. **Run**: `python test_model.py my_digit.png`
5. **See** the prediction!

## Files Created

- `save_model.py` - Reference for saving code
- `test_model.py` - Standalone test script
- `MODEL_USAGE_GUIDE.md` - This guide

## Your Model Stats

- Architecture: AlexNet (modified for MNIST)
- Training Accuracy: **98.73%**
- Input Size: 28x28 grayscale images
- Output: Digits 0-9
