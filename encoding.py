from numpy import ndarray

def predic_pixel(a: int, b: int, c: int) -> int:
    if c >= max(a, b):
        return min(a, b)
    elif c <= min(a, b):
        return max(a, b)
    else:
        return a + b - c
    
def predicive_encoding_2d(image: ndarray) -> ndarray:
    height, width = image.shape
    encoded_image = ndarray((height, width), dtype=image.dtype)

    for y in range(height):
        for x in range(width):
            if x == 0 or y == 0:
                encoded_image[y, x] = image[y, x]
            else:
                a = image[y, x - 1]
                b = image[y - 1, x]
                c = image[y - 1, x - 1]
                predicted = predic_pixel(a, b, c)
                encoded_image[y, x] = (image[y, x] - predicted) % 256

    return encoded_image


def predictive_decoding_2d(encoded_image: ndarray, quantizer=None) -> ndarray:
    """
    Reconstruct the image from encoded differences.
    If quantizer is provided, use inverse quantization.
    """
    height, width = encoded_image.shape
    decoded_image = ndarray((height, width), dtype=encoded_image.dtype)
    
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
                
                # Keep in 0-255 range
                decoded_image[y, x] = decoded_value % 256
    
    return decoded_image