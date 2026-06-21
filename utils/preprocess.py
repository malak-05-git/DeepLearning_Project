import numpy as np

def preprocess_image(img, model_type):

    img = img.convert("L")

    img = img.resize((28, 28))

    img = np.array(img).astype("float32")

    img = img / 255.0

    # inversion seulement si fond blanc
    if np.mean(img) > 0.5:
        img = 1 - img

    if model_type == "CNN":
        img = img.reshape(1, 28, 28, 1)

    else:
        img = img.reshape(1, 28, 28)

    return img