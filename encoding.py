import math
from Quantizer import Quantizer
import numpy as np

def predic_pixel(a: int, b: int, c: int) -> int:
    if c >= max(a, b):
        return min(a, b)
    elif c <= min(a, b):
        return max(a, b)
    else:
        return a + b - c
    
def predicive_encoding_2d(image: np.ndarray) -> tuple[np.ndarray, Quantizer]:
    height, width = image.shape
    difference = np.empty((height, width), dtype=np.int32)

    min_val = math.inf
    max_val = -math.inf

    for y in range(height):
        for x in range(width):
            if x == 0 or y == 0:
                difference[y, x] = image[y, x]
            else:
                a = image[y, x - 1]
                b = image[y - 1, x]
                c = image[y - 1, x - 1]
                predicted = predic_pixel(a, b, c)
                difference[y, x] = (image[y, x] - predicted)

            if difference[y, x] < min_val:
                min_val = difference[y, x]
            if difference[y, x] > max_val:
                max_val = difference[y, x]

    quantizer = Quantizer(min_val, max_val)
    quantized_difference = np.empty((height, width), dtype=difference.dtype)

    for y in range(height):
        for x in range(width):
            if x != 0 and y != 0:
                diff = difference[y, x]
                quantized_index = quantizer.quantize(diff)
                quantized_difference[y, x] = quantized_index
            else:
                quantized_difference[y, x] = difference[y, x]

    return quantized_difference, quantizer

def predictive_decoding_2d(encoded_image: np.ndarray, quantizer: Quantizer) -> np.ndarray:
    """
    Reconstruct the image from encoded differences.
    If quantizer is provided, use inverse quantization.
    """
    height, width = encoded_image.shape
    decoded_image = np.zeros((height, width), dtype=np.ndarray)
    
    for y in range(height):
        for x in range(width):
            if x == 0 or y == 0:
                # First row/column are stored directly
                decoded_image[y, x] = encoded_image[y, x]
            else:
                # Get neighboring pixels (already decoded)
                a = decoded_image[y, x - 1]
                b = decoded_image[y - 1, x]
                c = decoded_image[y - 1, x - 1]
                
                # Make the same prediction
                predicted = predic_pixel(a, b, c)
                
                # Get the encoded difference
                encoded_diff = encoded_image[y, x]

                
                # If quantizer is provided, apply inverse quantization
                if quantizer:
                    # encoded_diff is actually the quantization index
                    dequantized_diff = quantizer.inverse_quantize(encoded_diff)
                    decoded_value = (predicted + dequantized_diff)
                else:
                    # No quantization, encoded_diff is the actual difference
                    decoded_value = (predicted + encoded_diff)
                
                decoded_image[y, x] = decoded_value
    
    return decoded_image