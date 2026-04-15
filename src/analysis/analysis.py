import matplotlib.pyplot as plt
from datetime import datetime
import cv2
import os
import numpy as np

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(__file__)))
RESULTS_DIR = os.path.join(PROJECT_ROOT, "results")
PLOT_DIR = os.path.join(RESULTS_DIR, "plots")


def save_patch_probability_grid(patch_probs, image_name, save_dir=None):

    import os
    import matplotlib.pyplot as plt

    if save_dir is None:
        save_dir = os.path.join(PLOT_DIR, "patch_grids")

    os.makedirs(save_dir, exist_ok=True)

    grid = patch_probs.reshape(16,16)

    plt.figure(figsize=(5,5))
    plt.imshow(grid, cmap="jet")
    plt.colorbar()

    plt.title("Patch Probability Grid")

    plt.axis("off")

    base = os.path.splitext(image_name)[0]
    filepath = os.path.join(save_dir, f"{base}_patch_grid.png")

    plt.savefig(filepath, dpi=300, bbox_inches="tight")
    plt.close()


def save_real_heatmap(image, patch_probs, pred_label, gt_label, prob, image_name, save_dir=None):
    if save_dir is None:
        save_dir = os.path.join(PLOT_DIR, "patch_real_probability_map")
    save_patch_probability_grid(patch_probs, image_name)
    os.makedirs(save_dir, exist_ok=True)

    grid_size = int(np.sqrt(len(patch_probs)))

    heatmap = patch_probs.reshape(grid_size, grid_size)

    heatmap = cv2.resize(
        heatmap,
        (256,256),
        interpolation=cv2.INTER_CUBIC
    )

    heatmap = cv2.GaussianBlur(heatmap,(31,31),0)
    heatmap = np.clip(heatmap,0,None)
    heatmap = heatmap ** 1.5
    heatmap = (heatmap - heatmap.min()) / (heatmap.max() - heatmap.min() + 1e-8)

    plt.figure(figsize=(6,6))

    if image is not None:

        plt.imshow(image)
        plt.imshow(heatmap, cmap='jet', alpha=0.35)

    else:

        plt.imshow(heatmap, cmap='jet')

    plt.axis("off")

    plt.title(
        f"{image_name}\n"
        f"GT: {'Fake' if gt_label==0 else 'Real'} | "
        f"Pred: {'Fake' if pred_label==0 else 'Real'} | "
        f"P(Real)={prob:.3f}"
    )
    plt.colorbar()
    base = os.path.splitext(image_name)[0]
    filepath = os.path.join(save_dir, f"{base}_heatmap.png")

    plt.savefig(filepath, dpi=300, bbox_inches="tight")
    plt.close()

    print("Saved:", filepath)

def reconstruct_image_from_patches(patches):
    
    img = np.zeros((256,256,3), dtype=patches.dtype)

    idx = 0
    for y in range(16):
        for x in range(16):

            img[y*16:(y+1)*16, x*16:(x+1)*16] = patches[idx]
            idx += 1

    return img

def save_channel_importance_plot(scores, save_dir=None):
    if save_dir is None:
        save_dir = PLOT_DIR
    os.makedirs(save_dir, exist_ok=True)

    hopA = [f1 for (_, f1) in scores['HopA']]
    hopB = [f1 for (_, f1) in scores['HopB']]
    hopC = [f1 for (_, f1) in scores['HopC']]

    xA = range(len(hopA))
    xB = range(len(hopB))
    xC = range(len(hopC))

    plt.figure(figsize=(10,6))

    plt.plot(xA, hopA, marker='o', label="HopA")
    plt.plot(xB, hopB, marker='o', label="HopB")
    plt.plot(xC, hopC, marker='o', label="HopC")

    plt.xlabel("Channel Index")
    plt.ylabel("F1 Score")
    plt.title("Channel Discriminant Power")
    plt.legend()

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")

    filename = f"channel_importance_{timestamp}.png"
    filepath = os.path.join(save_dir, filename)

    plt.savefig(filepath, dpi=300, bbox_inches="tight")
    plt.close()

    print(f"Plot saved: {filepath}")

def save_channel_probability_distribution(probabilities, labels, save_dir=None):

    if save_dir is None:
        save_dir = PLOT_DIR
    os.makedirs(save_dir, exist_ok=True)

    labels = labels.flatten()

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")

    for i in range(probabilities.shape[1]):

        channel_probs = probabilities[:, i]

        real_probs = channel_probs[labels == 1]
        fake_probs = channel_probs[labels == 0]

        plt.figure(figsize=(8,5))

        plt.hist(real_probs, bins=50, alpha=0.6, label="Real", density=True)
        plt.hist(fake_probs, bins=50, alpha=0.6, label="Fake", density=True)

        plt.xlabel("Real Probability")
        plt.ylabel("Density")
        plt.title(f"Channel {i} Probability Distribution")
        plt.legend()

        filename = f"channel_{i}_prob_dist_{timestamp}.png"
        filepath = os.path.join(save_dir, filename)

        plt.savefig(filepath, dpi=300, bbox_inches="tight")
        plt.close()


