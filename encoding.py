import math
from Quantizer import Quantizer
import numpy as np

def predic_pixel(a:  int, b: int, c: int) -> int:
    if c >= max(a, b):
        return min(a, b)
    elif c <= min(a, b):
        return max(a, b)
    else:
        return a + b - c

def predicive_encoding_2d(image: np. ndarray, k_bits=2):
    height, width = image. shape
    difference = np.empty((height, width), dtype=np.int32)
    predicted_image = np.zeros((height, width), dtype=np.int32)
    
    # We need to build a closed-loop encoder
    # First, calculate differences using reconstructed values
    reconstructed = np.zeros((height, width), dtype=np.float64)
    
    # First pass: find min/max of differences (excluding boundaries)
    # to properly set up quantizer
    min_val = 0
    max_val = 0
    
    # Temporary pass to estimate difference range
    for y in range(height):
        for x in range(width):
            if x == 0 or y == 0:
                continue
            else:
                # Simple prediction using original for range estimation
                a = image[y, x - 1]
                b = image[y - 1, x]
                c = image[y - 1, x - 1]
                predicted = predic_pixel(int(a), int(b), int(c))
                diff = int(image[y, x]) - predicted
                if diff < min_val:
                    min_val = diff
                if diff > max_val: 
                    max_val = diff
    
    # Handle edge case
    if min_val == max_val: 
        max_val = min_val + 1
    if min_val >= 0:
        min_val = -1  # Ensure we have negative range
    if max_val <= 0:
        max_val = 1   # Ensure we have positive range
    
    # Create quantizer ONLY for the difference values (not boundary pixels)
    quantizer = Quantizer(min_val, max_val, k_bits)
    
    # Second pass: actual encoding with closed-loop reconstruction
    quantized_difference = np.empty((height, width), dtype=np.int32)
    dequantized_difference = np.zeros((height, width), dtype=np.float64)
    
    for y in range(height):
        for x in range(width):
            if x == 0 or y == 0:
                # Boundary:  store raw pixel value
                difference[y, x] = image[y, x]
                predicted_image[y, x] = image[y, x]
                quantized_difference[y, x] = image[y, x]  # Raw value, NOT quantized
                dequantized_difference[y, x] = 0
                reconstructed[y, x] = float(image[y, x])
            else: 
                # Interior pixels: use RECONSTRUCTED neighbors for prediction
                a = reconstructed[y, x - 1]
                b = reconstructed[y - 1, x]
                c = reconstructed[y - 1, x - 1]
                predicted = predic_pixel(int(a), int(b), int(c))
                predicted_image[y, x] = predicted
                
                # Difference between original and predicted
                diff = int(image[y, x]) - predicted
                difference[y, x] = diff
                
                # Quantize
                quantized_index = quantizer.quantize(diff)
                quantized_difference[y, x] = quantized_index
                
                # Dequantize
                dequant_diff = quantizer.inverse_quantize(quantized_index)
                dequantized_difference[y, x] = dequant_diff
                
                # Reconstruct (this is what decoder will compute)
                reconstructed_value = predicted + dequant_diff
                reconstructed[y, x] = np.clip(reconstructed_value, 0, 255)

    return {
        'original':  image. astype(np.uint8),
        'predicted': predicted_image. astype(np. uint8),
        'error': difference,
        'quantized':  quantized_difference,
        'dequantized': dequantized_difference,
        'quantizer': quantizer,
        'encoded': quantized_difference,
        'reconstructed': reconstructed. astype(np. uint8)
    }