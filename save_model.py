"""
Save the trained AlexNet model
Run this after training your model in the notebook
"""
import torch
import torch.nn as nn

# Define the AlexNet architecture (same as in notebook)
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


# Add this to your notebook after training:
"""
# Save the model (run this in your notebook after training)
torch.save(model.state_dict(), 'alexnet_mnist.pth')
print("Model saved as 'alexnet_mnist.pth'")

# Optionally, save the entire model (including architecture)
torch.save(model, 'alexnet_mnist_full.pth')
print("Full model saved as 'alexnet_mnist_full.pth'")
"""

print("Copy the code in quotes to your notebook to save the model!")
