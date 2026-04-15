import os
import numpy as np
import matplotlib.pyplot as plt
import cv2

from analysis import reconstruct_image_from_patches

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(__file__)))
RESULTS_DIR = os.path.join(PROJECT_ROOT, "results")
PLOT_DIR = os.path.join(RESULTS_DIR, "plots")

def normalize_map(fmap):

    fmap = np.abs(fmap)

    fmap = (fmap - fmap.min()) / (fmap.max() - fmap.min() + 1e-8)

    return fmap


def plot_channels(image, feature_map, channels, title, save_path):

    rows = len(channels)

    plt.figure(figsize=(9,3*rows))

    for i, ch in enumerate(channels):

        fmap = feature_map[:,:,ch]

        fmap = normalize_map(fmap)

        fmap_resized = cv2.resize(fmap,(256,256))

        # Column 1 → Original image
        plt.subplot(rows,3,i*3+1)
        plt.imshow(image)
        plt.title("Input Image")
        plt.axis("off")

        # Column 2 → Saab feature
        plt.subplot(rows,3,i*3+2)
        plt.imshow(fmap,cmap="gray")
        plt.title(f"Saab Feature Ch{ch}")
        plt.axis("off")

        # Column 3 → Heatmap overlay
        plt.subplot(rows,3,i*3+3)
        plt.imshow(image)
        plt.imshow(fmap_resized,cmap="jet",alpha=0.4)
        plt.title("Heatmap")
        plt.axis("off")

    plt.suptitle(title)

    plt.tight_layout()

    plt.savefig(save_path,dpi=300)

    plt.close()

def plot_all_hops(image, fmapA, fmapB, fmapC, channelsA, channelsB, channelsC, save_path):

    rows = len(channelsA)
    cols = 7

    plt.figure(figsize=(18,3*rows))

    for i in range(rows):

        chA = channelsA[i]
        chB = channelsB[i]
        chC = channelsC[i]

        fmapA_ch = normalize_map(fmapA[:,:,chA])
        fmapB_ch = normalize_map(fmapB[:,:,chB])
        fmapC_ch = normalize_map(fmapC[:,:,chC])

        fmapA_big = cv2.resize(fmapA_ch,(256,256))
        fmapB_big = cv2.resize(fmapB_ch,(256,256))
        fmapC_big = cv2.resize(fmapC_ch,(256,256))

        # Original Image
        plt.subplot(rows,cols,i*cols+1)
        plt.imshow(image)
        plt.title("Input")
        plt.axis("off")

        # HopA feature
        plt.subplot(rows,cols,i*cols+2)
        plt.imshow(fmapA_ch,cmap="gray")
        plt.title(f"HopA Ch{chA}")
        plt.axis("off")

        # HopA heatmap
        plt.subplot(rows,cols,i*cols+3)
        plt.imshow(image)
        plt.imshow(fmapA_big,cmap="jet",alpha=0.4)
        plt.axis("off")

        # HopB feature
        plt.subplot(rows,cols,i*cols+4)
        plt.imshow(fmapB_ch,cmap="gray")
        plt.title(f"HopB Ch{chB}")
        plt.axis("off")

        # HopB heatmap
        plt.subplot(rows,cols,i*cols+5)
        plt.imshow(image)
        plt.imshow(fmapB_big,cmap="jet",alpha=0.4)
        plt.axis("off")

        # HopC feature
        plt.subplot(rows,cols,i*cols+6)
        plt.imshow(fmapC_ch,cmap="gray")
        plt.title(f"HopC Ch{chC}")
        plt.axis("off")

        # HopC heatmap
        plt.subplot(rows,cols,i*cols+7)
        plt.imshow(image)
        plt.imshow(fmapC_big,cmap="jet",alpha=0.4)
        plt.axis("off")

    plt.tight_layout()

    plt.savefig(save_path,dpi=300)
    plt.close()

def visualize_all(images, labels, saab_features):

    channelsA=[0,1,2,4]
    channelsB=[0,1,4,8]
    channelsC=[0,1,6,12]

    patches_per_image=256

    base_dir=os.path.join(PLOT_DIR, "hop_combined")

    os.makedirs(base_dir,exist_ok=True)

    num_images=len(labels)

    for img_idx in range(num_images):

        label=labels[img_idx]

        label_dir="real" if label==1 else "fake"

        img_dir=os.path.join(base_dir,label_dir)

        os.makedirs(img_dir,exist_ok=True)

        image=reconstruct_image_from_patches(images[img_idx])

        patch_idx=img_idx*patches_per_image

        fmapA=saab_features["HopA"][0][patch_idx]
        fmapB=saab_features["HopB"][0][patch_idx]
        fmapC=saab_features["HopC"][0][patch_idx]

        save_path=os.path.join(img_dir,f"image_{img_idx}.png")

        plot_all_hops(
            image,
            fmapA,
            fmapB,
            fmapC,
            channelsA,
            channelsB,
            channelsC,
            save_path
        )