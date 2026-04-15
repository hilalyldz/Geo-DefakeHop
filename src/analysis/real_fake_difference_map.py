import os
import numpy as np
import matplotlib.pyplot as plt
import cv2
from src.analysis.analysis import reconstruct_image_from_patches

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(__file__)))
RESULTS_DIR = os.path.join(PROJECT_ROOT, "results")
PLOT_DIR = os.path.join(RESULTS_DIR, "plots")

def reconstruct_saab_response(patch_features, channel):

    grid_size = 16

    h = patch_features.shape[1]
    w = patch_features.shape[2]

    canvas = np.zeros((grid_size*h, grid_size*w))

    idx = 0

    for y in range(grid_size):
        for x in range(grid_size):

            fmap = patch_features[idx,:,:,channel]

            canvas[y*h:(y+1)*h, x*w:(x+1)*w] = fmap

            idx += 1

    return canvas


def compute_difference_map(images, labels, saab_features):

    base_dir = os.path.join(PLOT_DIR, "difference_maps")
    os.makedirs(base_dir, exist_ok=True)

    '''
    hop_channels = {
        "HopA":[0,1,2,4],
        "HopB":[0,1,4,8],
        "HopC":[0,1,6,12]
    }
    '''
    hop_channels = {
        "HopA":[0,1,2,4],
        "HopB":[0,1,4,6],
        "HopC":[0,1,4,8]
    }

    patches_per_image = 256

    for hop in ["HopA","HopB","HopC"]:

        features = saab_features[hop][0]
        channels = hop_channels[hop]

        real_maps = []
        fake_maps = []

        for img_idx,label in enumerate(labels):

            start = img_idx*patches_per_image
            end = start+patches_per_image

            patch_features = features[start:end]

            for ch in channels:

                resp = reconstruct_saab_response(patch_features,ch)

                if label == 1:
                    real_maps.append((ch,resp))
                else:
                    fake_maps.append((ch,resp))

        rows = len(channels)

        plt.figure(figsize=(10,3*rows))

        for i,ch in enumerate(channels):

            real_stack = np.array([m for c,m in real_maps if c==ch])
            fake_stack = np.array([m for c,m in fake_maps if c==ch])

            real_mean = np.mean(real_stack,axis=0)
            fake_mean = np.mean(fake_stack,axis=0)

            diff = fake_mean - real_mean

            # ⭐ sign bilgisini koruyan normalization
            max_val = np.max(np.abs(diff))

            # Difference map
            plt.subplot(rows,2,i*2+1)

            plt.imshow(diff,
                       cmap="seismic",
                       vmin=-max_val,
                       vmax=max_val)

            plt.title(f"{hop} Channel {ch}\n(Fake − Real)")
            plt.axis("off")

            # ⭐ Orijinal görüntü ile overlay
            example_image = reconstruct_image_from_patches(images[0])

            diff_resized = cv2.resize(diff, (256,256))

            plt.subplot(rows,2,i*2+2)

            plt.imshow(example_image)
            plt.imshow(diff_resized,
                       cmap="seismic",
                       alpha=0.5,
                       vmin=-max_val,
                       vmax=max_val)

            plt.title("Overlay on Image")
            plt.axis("off")

        plt.tight_layout()

        plt.savefig(f"{base_dir}/{hop}_difference_map.png",dpi=300)

        plt.close()