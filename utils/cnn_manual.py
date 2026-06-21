import numpy as np

def manual_convolution(image, kernel):
    return np.convolve(image.flatten(), kernel.flatten(), mode='same')