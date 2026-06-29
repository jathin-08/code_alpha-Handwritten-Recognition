import os
import random
import numpy as np
import matplotlib.pyplot as plt
from PIL import Image, ImageDraw, ImageFont, ImageOps
import config

def generate_synthetic_dataset(num_train_per_class=50, num_test_per_class=15):
    """
    Generates a synthetic dataset of handwritten-like character images using system fonts.
    This creates characters in folders dataset/train/<label>/ and dataset/test/<label>/.
    Classes include digits (0-9) and uppercase letters (A-Z).
    """
    print("Generating synthetic handwritten character dataset...")
    config.init_directories()

    # Classes: Digits 0-9 and Letters A-Z
    classes = [str(i) for i in range(10)] + [chr(i) for i in range(ord('A'), ord('Z') + 1)]
    
    # Try to load Windows system fonts. Fallback to default if not found.
    font_paths = [
        r"C:\Windows\Fonts\arial.ttf",
        r"C:\Windows\Fonts\times.ttf",
        r"C:\Windows\Fonts\cour.ttf",
        r"C:\Windows\Fonts\calibri.ttf",
        r"C:\Windows\Fonts\consolas.ttf"
    ]
    
    loaded_fonts = []
    for path in font_paths:
        if os.path.exists(path):
            try:
                # Load with sizes around 20-24 to fit well in 28x28 with padding
                loaded_fonts.append((ImageFont.truetype(path, 22), os.path.basename(path)))
            except Exception:
                pass
                
    if not loaded_fonts:
        print("Warning: No system TTF fonts found. Falling back to PIL default font (will have less variation).")
        loaded_fonts.append((ImageFont.load_default(), "default"))

    def create_single_char_image(char, font_tuple):
        font, font_name = font_tuple
        
        # 1. Start with a black image (MNIST style: white character on black background)
        # We make it larger (e.g. 40x40) to apply rotation/shift without cropping, then downscale
        canvas_size = 40
        img = Image.new("L", (canvas_size, canvas_size), color=0)
        draw = ImageDraw.Draw(img)
        
        # 2. Draw text in the middle
        # Get bounding box of text to center it
        if hasattr(draw, "textbbox"):
            bbox = draw.textbbox((0, 0), char, font=font)
            w = bbox[2] - bbox[0]
            h = bbox[3] - bbox[1]
        else:
            # Fallback for older PIL versions
            w, h = draw.textsize(char, font=font) if hasattr(draw, "textsize") else (14, 14)
            
        x = (canvas_size - w) / 2
        y = (canvas_size - h) / 2 - 2 # adjust offset slightly up
        
        # Draw the character in white
        draw.text((x, y), char, fill=255, font=font)
        
        # 3. Apply transformations to mimic handwriting:
        # A. Random rotation
        angle = random.uniform(-18, 18)
        img = img.rotate(angle, resample=Image.BILINEAR)
        
        # B. Random translation (shift)
        dx = random.randint(-3, 3)
        dy = random.randint(-3, 3)
        img = ImageOps.expand(img, border=4, fill=0) # add margin
        img = img.crop((4 - dx, 4 - dy, canvas_size + 4 - dx, canvas_size + 4 - dy))
        
        # C. Resize to standard size (28x28)
        img = img.resize((config.IMG_WIDTH, config.IMG_HEIGHT), Image.LANCZOS)
        
        # D. Add slight gaussian noise or blur to make it look "handwritten"
        arr = np.array(img, dtype=np.float32)
        noise = np.random.normal(0, 8, arr.shape)
        arr = np.clip(arr + noise, 0, 255).astype(np.uint8)
        
        return Image.fromarray(arr)

    # Generate train and test datasets
    for split_name, count in [("train", num_train_per_class), ("test", num_test_per_class)]:
        split_dir = config.TRAIN_DIR if split_name == "train" else config.TEST_DIR
        print(f"Creating {split_name} images ({count} images per class for {len(classes)} classes)...")
        
        for char in classes:
            char_dir = os.path.join(split_dir, char)
            os.makedirs(char_dir, exist_ok=True)
            
            # Add a .gitkeep to each folder so git tracking works if empty
            with open(os.path.join(char_dir, ".gitkeep"), "w") as f:
                pass
            
            for i in range(count):
                # Pick a random font
                font_tuple = random.choice(loaded_fonts)
                char_img = create_single_char_image(char, font_tuple)
                
                # Save image
                img_path = os.path.join(char_dir, f"{char}_{i}.png")
                char_img.save(img_path)
                
    print("Dataset generation completed successfully!")


def plot_training_history(history, accuracy_path, loss_path):
    """
    Plots training and validation accuracy/loss history.
    """
    os.makedirs(os.path.dirname(accuracy_path), exist_ok=True)
    
    # 1. Plot Accuracy
    plt.figure(figsize=(8, 5))
    plt.plot(history['accuracy'], label='Training Accuracy', color='#4f46e5', linewidth=2)
    if 'val_accuracy' in history:
        plt.plot(history['val_accuracy'], label='Validation Accuracy', color='#10b981', linewidth=2)
    plt.title('Model Accuracy over Epochs', fontsize=14, fontweight='bold', pad=15)
    plt.xlabel('Epochs', fontsize=12)
    plt.ylabel('Accuracy', fontsize=12)
    plt.legend(loc='lower right', frameon=True)
    plt.grid(True, linestyle='--', alpha=0.6)
    plt.tight_layout()
    plt.savefig(accuracy_path, dpi=150)
    plt.close()
    
    # 2. Plot Loss
    plt.figure(figsize=(8, 5))
    plt.plot(history['loss'], label='Training Loss', color='#ef4444', linewidth=2)
    if 'val_loss' in history:
        plt.plot(history['val_loss'], label='Validation Loss', color='#f59e0b', linewidth=2)
    plt.title('Model Loss over Epochs', fontsize=14, fontweight='bold', pad=15)
    plt.xlabel('Epochs', fontsize=12)
    plt.ylabel('Loss', fontsize=12)
    plt.legend(loc='upper right', frameon=True)
    plt.grid(True, linestyle='--', alpha=0.6)
    plt.tight_layout()
    plt.savefig(loss_path, dpi=150)
    plt.close()
    
    print(f"Saved accuracy plot to: {accuracy_path}")
    print(f"Saved loss plot to: {loss_path}")
