# Handwritten Character Recognition Dataset

This directory contains the dataset used for training and evaluating the convolutional neural network (CNN) model.

## Folder Structure

```
dataset/
├── train/
│   ├── 0/
│   ├── 1/
│   │   └── ...
│   ├── A/
│   ├── B/
│   └── ... (one folder per class containing training images)
└── test/
    ├── 0/
    ├── 1/
    ├── A/
    ├── B/
    └── ... (one folder per class containing test images)
```

## How to Populate

You can populate this dataset in two ways:

1. **Automatic Synthetic Data (Default)**
   Run the utility generator script:
   ```bash
   python main.py --generate
   ```
   This generates synthetic characters (A-Z and 0-9) using installed system fonts, complete with rotations, translations, and noise. It populates both splits automatically.

2. **Custom Handwritten Characters**
   You can place your own custom character folders in `dataset/train/` and `dataset/test/`.
   - Create directories named after each character (e.g., `A`, `B`, `C`, `0`, `1`, etc.).
   - Place grayscale or RGB character images in their respective directories.
   - Run training (`python main.py --train`) to train the model on your custom dataset. The code dynamically detects all directory names as labels.
