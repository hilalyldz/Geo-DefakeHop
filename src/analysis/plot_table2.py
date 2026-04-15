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

def plot_table2(image, patch_features, channels, save_path, hop_name,
                gt_label=None, pred_label=None, prob=None):

    rows = len(channels)

    plt.figure(figsize=(9,3*rows))

    for i,ch in enumerate(channels):

        response = reconstruct_saab_response(patch_features, ch)

        response = np.abs(response)
        response = (response-response.min())/(response.max()-response.min()+1e-8)

        response_big = cv2.resize(response,(256,256))

        # Input
        plt.subplot(rows,3,i*3+1)
        plt.imshow(image)

        if i == 0:  # sadece ilk satıra info yaz
            info = f"GT: {'Real' if gt_label==1 else 'Fake'}"
            if pred_label is not None:
                info += f"\nPred: {'Real' if pred_label==1 else 'Fake'}"
            if prob is not None:
                info += f"\nP(Real): {prob:.3f}"

            plt.title(info)

        else:
            plt.title("Input Image")

        plt.axis("off")

        # Saab feature
        plt.subplot(rows,3,i*3+2)
        plt.imshow(response,cmap="gray")
        plt.title(f"{hop_name} Ch{ch}")
        plt.axis("off")

        # Heatmap
        plt.subplot(rows,3,i*3+3)
        plt.imshow(image)
        plt.imshow(response_big,cmap="jet",alpha=0.4)
        plt.title("Heatmap")
        plt.axis("off")

    plt.tight_layout()
    plt.savefig(save_path,dpi=300)
    plt.close()

def visualize_table2(images, labels, saab_features, pred=None, prob=None):

    base_dir= os.path.join(PLOT_DIR, "table2")
    os.makedirs(base_dir,exist_ok=True)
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

    patches_per_image=256

    for img_idx in range(len(labels)):

        image=reconstruct_image_from_patches(images[img_idx])

        start=img_idx*patches_per_image
        end=start+patches_per_image

        label_dir="real" if labels[img_idx]==1 else "fake"

        img_dir=os.path.join(base_dir,label_dir,f"image_{img_idx}")
        os.makedirs(img_dir,exist_ok=True)

        for hop in ["HopA","HopB","HopC"]:

            patch_features = saab_features[hop][0][start:end]
            channels = hop_channels[hop]

            save_path=os.path.join(img_dir,f"{hop}.png")

            plot_table2(
                image,
                patch_features,
                channels,
                save_path,
                hop,
                gt_label=labels[img_idx],
                pred_label=None if pred is None else pred[img_idx],
                prob=None if prob is None else prob[img_idx]
            )