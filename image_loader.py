from PIL import Image
from numpy import array
import numpy as np

def load_image_as_array(image_path) -> array:

    img = Image.open(image_path).convert("RGB")
    return array(img)

def encode_image_3c_to_1c(image_array: array) -> np.ndarray:
    height, width, _ = image_array.shape
    encoded_image = array([
        [encode_3c_to_1c(image_array[y, x]) for x in range(width)] 
        for y in range(height)
        ], dtype=np.uint32)
    return encoded_image

def decode_image_1c_to_3c(encoded_image: array) -> array:
    height, width = encoded_image.shape
    decoded_image = array([
        [decode_1c_to_3c(encoded_image[y, x]) for x in range(width)] 
        for y in range(height)
        ], dtype=np.uint8)
    return decoded_image

def encode_3c_to_1c(pixel: array) -> int:
    r, g, b = pixel
    return (r << 16) + (g << 8) + b

def decode_1c_to_3c(encoded_pixel: int) -> array:
    r = (encoded_pixel >> 16) & 0xFF
    g = (encoded_pixel >> 8) & 0xFF
    b = encoded_pixel & 0xFF

    return array([r, g, b])