import numpy as np
import matplotlib.pyplot as plt
import os

def compute_channel_response(saab_features, labels, hop="HopB"):

    features = saab_features[hop][0]

    num_channels = features.shape[-1]

    real_resp = []
    fake_resp = []

    for fmap, label in zip(features, np.repeat(labels,256)):

        for ch in range(num_channels):

            val = np.mean(np.abs(fmap[:,:,ch]))

            if label == 1:
                real_resp.append((ch,val))
            else:
                fake_resp.append((ch,val))

    real_resp = np.array(real_resp)
    fake_resp = np.array(fake_resp)

    real_mean = []
    fake_mean = []

    for ch in range(num_channels):

        real_mean.append(np.mean(real_resp[real_resp[:,0]==ch][:,1]))
        fake_mean.append(np.mean(fake_resp[fake_resp[:,0]==ch][:,1]))

    return np.array(real_mean), np.array(fake_mean)

def plot_frequency_response(real_mean, fake_mean, hop, save_dir=None):
    # 👉 default path
    if save_dir is None:
        PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(__file__)))
        save_dir = os.path.join(PROJECT_ROOT, "results", "plots", "frequency")

    # 👉 klasörü oluştur (EN KRİTİK SATIR)
    os.makedirs(save_dir, exist_ok=True)

    channels = np.arange(len(real_mean))

    plt.figure(figsize=(8,5))

    plt.plot(channels, real_mean, marker='o', label="Real")
    plt.plot(channels, fake_mean, marker='o', label="Fake")

    plt.xlabel("Channel Index")
    plt.ylabel("Average Activation")

    plt.title(f"{hop} Frequency Response")

    plt.legend()

    plt.grid()

    save_path = os.path.join(save_dir, f"{hop}_frequency_response.png")

    plt.savefig(save_path)

    plt.close()