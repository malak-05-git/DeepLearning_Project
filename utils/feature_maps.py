import matplotlib.pyplot as plt

def plot_feature_map(feature):
    plt.imshow(feature[0], cmap='gray')
    plt.title("Feature Map")
    plt.show()