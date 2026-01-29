# Better Workflow - No Code Duplication!

## File Structure (Best Practice)

```
your_project/
├── model.py              # ✅ SINGLE model definition
├── train.ipynb           # Training notebook
├── test_model.py         # Testing script
└── alexnet_mnist.pth     # Saved weights
```

## How to Use

### 1. In Your Jupyter Notebook (Training)

**Replace** the model definition with an import:

```python
# ❌ OLD WAY (bad - duplicates code)
class AlexNet(nn.Module):
    def __init__(self, num=10):
        ...

# ✅ NEW WAY (good - reuses code)
from model import AlexNet

# Now use it as before:
model = AlexNet()
device = torch.device("mps") if torch.backends.mps.is_available() else torch.device("cpu")
model = model.to(device)

# Train, test, save...
```

### 2. In test_model.py (Already Updated!)

The test script now imports from `model.py`:

```python
from model import AlexNet  # ✅ No duplication!
```

### 3. If You Modify the Model

Just edit **ONE file** (`model.py`), and both training and testing automatically use the new architecture!

```python
# Edit model.py:
nn.Conv2d(1, 512, ...)  # Change from 256 to 512

# Both notebook and test_model.py get the update automatically! ✅
```

## Why This is Better

### ❌ Old Way (3 files with model definition)
```
notebook: class AlexNet...  ← duplicate
test_model.py: class AlexNet...  ← duplicate
save_model.py: class AlexNet...  ← duplicate
```
**Problem:** Change the model? Update 3 files! Easy to forget one and get errors.

### ✅ New Way (1 file with model definition)
```
model.py: class AlexNet...  ← SINGLE SOURCE OF TRUTH
notebook: from model import AlexNet
test_model.py: from model import AlexNet
```
**Benefit:** Change the model? Update 1 file! Everything else automatically syncs.

## What to Do Now

1. **Keep:** `model.py` (the single source of truth)
2. **Update:** Your notebook to import from `model.py`
3. **Keep:** Updated `test_model.py` (already imports from `model.py`)
4. **Delete:** `save_model.py` (it was just documentation)

## Bonus: Even Better Organization

For larger projects:

```
your_project/
├── models/
│   └── alexnet.py        # Model definition
├── utils/
│   ├── data_loader.py    # Data loading code
│   └── preprocessing.py  # Image preprocessing
├── train.py              # Training script
├── test.py               # Testing script
└── notebooks/
    └── experiments.ipynb # Exploratory work
```

This follows the **DRY principle** (Don't Repeat Yourself) - a fundamental rule in software engineering!
