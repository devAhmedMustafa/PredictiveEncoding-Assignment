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
    
def predicive_encoding_2d(image: np.ndarray, k_bits=2):
    height, width = image.shape
    difference = np.empty((height, width), dtype=np.int32)
    predicted_image = np.zeros((height, width), dtype=np.int32)

    min_val = math.inf
    max_val = -math.inf

    for y in range(height):
        for x in range(width):
            if x == 0 or y == 0:
                difference[y, x] = image[y, x]
                predicted_image[y, x] = image[y, x]
            else:
                a = image[y, x - 1]
                b = image[y - 1, x]
                c = image[y - 1, x - 1]
                predicted = predic_pixel(a, b, c)
                predicted_image[y, x] = predicted
                difference[y, x] = (image[y, x] - predicted)

            if difference[y, x] < min_val:
                min_val = difference[y, x]
            if difference[y, x] > max_val:
                max_val = difference[y, x]

    quantizer = Quantizer(min_val, max_val, k_bits)
    quantized_difference = np.empty((height, width), dtype=difference.dtype)
    dequantized_difference = np.zeros((height, width), dtype=np.float64)

    for y in range(height):
        for x in range(width):
            if x != 0 and y != 0:
                diff = difference[y, x]
                quantized_index = quantizer.quantize(diff)
                quantized_difference[y, x] = quantized_index
                dequantized_difference[y, x] = quantizer.inverse_quantize(quantized_index)
            else:
                quantized_difference[y, x] = difference[y, x]
                dequantized_difference[y, x] = 0

    return {
        'original': image.astype(np.uint8),
        'predicted': predicted_image.astype(np.uint8),
        'error': difference,
        'quantized': quantized_difference,
        'dequantized': dequantized_difference,
        'quantizer': quantizer,
        'encoded': quantized_difference
    }

