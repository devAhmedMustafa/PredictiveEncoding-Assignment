from encoding import predicive_encoding_2d
from reconstruction import reconstruct_image
from image_loader import load_image_as_array, encode_image_3c_to_1c, decode_image_1c_to_3c
import numpy as np

if __name__ == "__main__":

    image_path = "image.jpg"

    image = load_image_as_array(image_path)

    R = image[:, :, 0].astype(np.int32)
    G = image[:, :, 1].astype(np.int32)
    B = image[:, :, 2].astype(np.int32)

    vectorized_encode_R, qr = predicive_encoding_2d(R)
    vectorized_encode_G, qg = predicive_encoding_2d(G)
    vectorized_encode_B, qb = predicive_encoding_2d(B)

    print("Encoded Red Image:\n", vectorized_encode_B)
    