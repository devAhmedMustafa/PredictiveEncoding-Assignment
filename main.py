from image_loader import encode_image_3c_to_1c, load_image_as_array
from Quantizer import Quantizer


if __name__ == "__main__":

    image_path = "image.jpg"
    image_array = load_image_as_array(image_path)
    flat_image = encode_image_3c_to_1c(image_array)
    print(flat_image)