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

