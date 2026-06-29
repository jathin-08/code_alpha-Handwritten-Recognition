import numpy as np
from PIL import Image, ImageOps
import config

def preprocess_image(pil_img, invert_if_bright=True):
    """
    Preprocesses a PIL Image for model training or inference:
    1. Converts to grayscale.
    2. Auto-inverts if background is bright (white background, black stroke) -> standard is black background, white stroke.
    3. Resizes to config dimensions (28x28).
    4. Converts to float32 NumPy array and normalizes pixels to [0, 1].
    5. Adds channel dimension (28, 28, 1).
    """
    # Convert to grayscale
    img = pil_img.convert("L")
    
    # Check if we should invert colors
    # Typically, if the average value of border pixels or overall image is bright (>127),
    # it indicates light background, which we need to invert to black background for CNN.
    if invert_if_bright:
        arr_temp = np.array(img)
        # Check average of edge pixels (first/last rows and columns)
        edges = np.concatenate([
            arr_temp[0, :], arr_temp[-1, :],
            arr_temp[:, 0], arr_temp[:, -1]
        ])
        if np.mean(edges) > 127:
            img = ImageOps.invert(img)
            
    # Resize to config size
    img = img.resize((config.IMG_WIDTH, config.IMG_HEIGHT), Image.LANCZOS)
    
    # Convert to numpy array and normalize
    img_arr = np.array(img, dtype=np.float32) / 255.0
    
    # Expand dims to shape (28, 28, 1)
    img_arr = np.expand_dims(img_arr, axis=-1)
    
    return img_arr
