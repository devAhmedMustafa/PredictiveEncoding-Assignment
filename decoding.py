import numpy as np
from encoding import predic_pixel


def decode_from_compressed(encoded_data, quantizer):
    """
    Decode image from compressed data (for decompression menu).
    This reconstructs from scratch - the ONLY place decompression happens. 
    """
    height, width = encoded_data.shape
    decoded_image = np. zeros((height, width), dtype=np.float64)

    for y in range(height):
        for x in range(width):
            if x == 0 or y == 0:
                # Boundary pixels: encoded_data contains RAW pixel values (0-255)
                decoded_image[y, x] = float(encoded_data[y, x])
            else:
                # Interior pixels: use reconstructed neighbors for prediction
                a = decoded_image[y, x - 1]
                b = decoded_image[y - 1, x]
                c = decoded_image[y - 1, x - 1]
                predicted = predic_pixel(int(a), int(b), int(c))
                
                # encoded_data contains quantized INDEX (0 to 2^k - 1)
                quantized_index = int(encoded_data[y, x])
                
                # Dequantize to get the reconstructed difference
                dequantized_diff = quantizer.inverse_quantize(quantized_index)
                
                # Reconstruct pixel
                decoded_value = predicted + dequantized_diff
                decoded_image[y, x] = np.clip(decoded_value, 0, 255)

    return decoded_image. astype(np. uint8)