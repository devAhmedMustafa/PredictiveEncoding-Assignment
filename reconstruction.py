# reconstruction.py
import numpy as np
from numpy import ndarray
from image_loader import decode_1c_to_3c
from encoding import predictive_decoding_2d

def reconstruct_image(encoded_data: ndarray, quantizer=None, is_3channel=False) -> ndarray:
    """
    Reconstruct image from encoded data.
    
    Args:
        encoded_data: 2D array of encoded differences/indices
        quantizer: Quantizer object (if quantization was used)
        is_3channel: Whether to decode back to 3 channels (RGB)
    
    Returns:
        Reconstructed image array
    """
    # Step 1: Decode the 2D predictive coding
    reconstructed_2d = predictive_decoding_2d(encoded_data, quantizer)
    
    # Step 2: Convert back to 3 channels if needed
    if is_3channel:
        height, width = reconstructed_2d.shape
        reconstructed_3d = np.zeros((height, width, 3), dtype=np.uint8)
        
        for y in range(height):
            for x in range(width):
                reconstructed_3d[y, x] = decode_1c_to_3c(int(reconstructed_2d[y, x]))
        
        return reconstructed_3d
    
    return reconstructed_2d