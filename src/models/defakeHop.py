import os
import shutil
import pickle
import numpy as np
from xgboost import XGBClassifier
from sklearn.decomposition import PCA
from src.models.cw_Saab import MultiChannelWiseSaab
from sklearn.model_selection import train_test_split
from sklearn.metrics import f1_score

from src.analysis.analysis import save_channel_importance_plot, save_channel_probability_distribution

class DefakeHop():
    def __init__(self, num_hop=3, kernel_sizes=[3,3,3], split_thr=0.01, keep_thr=0.001, max_channels=[10,10,10], spatial_components=[0.95,0.95,0.95], n_jobs=4): #Decide number of max channels
        self.num_hop = num_hop
        self.kernel_sizes = kernel_sizes
        self.split_thr = split_thr
        self.keep_thr = keep_thr
        self.max_channels = max_channels
        self.spatial_components = spatial_components
        self.multi_cwSaab = None
        self.spatial_PCA = {}
        self.channel_wise_clf = {}
        self.features = {}
        self.n_jobs = n_jobs
        self.selected_channels = None
        self.patch_probs = None

    def fit(self, images, labels):
        if images.ndim == 5:
            N, P, H, W, C = images.shape
            image_labels = labels.copy()
            labels = np.repeat(labels, P)
        # Feature Extraction
        saab_features = []

        self.fit_multi_cwSaab(images)
        saab_features = self.transform_multi_cwSaab(images)

        self.features = {}

        if 'HopA' not in self.features:
            self.features['HopA'] = []
        features_a = saab_features['HopA']
        num_channels = features_a[0].shape[-1]
        channel_wise_features = [[] for _ in range(num_channels)]
        for index in range(len(features_a)):
            feature_block = np.squeeze(features_a[index])  # (H,W,C)
            for channel in range(feature_block.shape[-1]):
                channel_wise_features[channel].append(
                    feature_block[:, :, channel])
        self.features['HopA'] = channel_wise_features

        if 'HopB' not in self.features:
            self.features['HopB'] = []
        features_b = saab_features['HopB']
        num_channels = features_b[0].shape[-1]
        channel_wise_features = [[] for _ in range(num_channels)]
        for index in range(len(features_b)):
            feature_block = np.squeeze(features_b[index])  # (H,W,C)
            for channel in range(feature_block.shape[-1]):
                channel_wise_features[channel].append(
                    feature_block[:, :, channel])
        self.features['HopB'] = channel_wise_features

        if 'HopC' not in self.features:
            self.features['HopC'] = []
        features_c = saab_features['HopC']
        num_channels = features_c[0].shape[-1]
        channel_wise_features = [[] for _ in range(num_channels)]
        for index in range(len(features_c)):
            feature_block = np.squeeze(features_c[index])  # (H,W,C)
            for channel in range(feature_block.shape[-1]):
                channel_wise_features[channel].append(
                    feature_block[:, :, channel])
        self.features['HopC'] = channel_wise_features

        scores = fit_all_channel_wise_clf(self.features, labels, n_jobs=4)
        save_channel_importance_plot(scores)
        self.selected_channels = {
            'HopA': sorted(scores['HopA'], key=lambda x: x[1], reverse=True)[:3],
            'HopB': sorted(scores['HopB'], key=lambda x: x[1], reverse=True)[:3],
            'HopC': sorted(scores['HopC'], key=lambda x: x[1], reverse=True)[:3],
        }
        del images
        del saab_features

        # Part 2: Discriminant Channel Selection (channel-wise classification)
        self.set_all_channel_wise_clf()
        features = self.predict_all_channel_wise_clf(self.features)
        save_channel_probability_distribution(features, labels)
        # ---------------------------
        # PATCH → IMAGE aggregation
        # ---------------------------

        num_patches = P
        num_channels = features.shape[1]

        # reshape patch features → image features
        features = features.reshape(N, num_patches * num_channels)

        self.features = {}
        return features

    def predict(self, images): # Test Part
        if images.ndim == 5:
            N, P, H, W, C = images.shape
        saab_features = self.transform_multi_cwSaab(images)
        self.features = {}


        if 'HopA' not in self.features:
            self.features['HopA'] = []
        features_a = saab_features['HopA']
        num_channels = features_a[0].shape[-1]
        channel_wise_features = [[] for _ in range(num_channels)]
        for index in range(len(features_a)):
            feature_block = np.squeeze(features_a[index])
            for channel in range(feature_block.shape[-1]):
                channel_wise_features[channel].append(
                    feature_block[:, :, channel])
        self.features['HopA'] = channel_wise_features

        if 'HopB' not in self.features:
            self.features['HopB'] = []
        features_b = saab_features['HopB']
        num_channels = features_b[0].shape[-1]
        channel_wise_features = [[] for _ in range(num_channels)]
        for index in range(len(features_b)):
            feature_block = np.squeeze(features_b[index])
            for channel in range(feature_block.shape[-1]):
                channel_wise_features[channel].append(
                    feature_block[:, :, channel])
        self.features['HopB'] = channel_wise_features

        if 'HopC' not in self.features:
            self.features['HopC'] = []
        features_c = saab_features['HopC']
        num_channels = features_c[0].shape[-1]
        channel_wise_features = [[] for _ in range(num_channels)]
        for index in range(len(features_c)):
            feature_block = np.squeeze(features_c[index])
            for channel in range(feature_block.shape[-1]):
                channel_wise_features[channel].append(
                    feature_block[:, :, channel])
        self.features['HopC'] = channel_wise_features

        del saab_features
        N, P, H, W, C = images.shape
        # Part 2: Semantic Meaning Distillation (Soft Classifiers)
        features = self.predict_all_channel_wise_clf(self.features)
        # patch probability
        patch_probs = np.mean(features, axis=1)

        # reshape → image × patch
        self.patch_probs = patch_probs.reshape(N, P)
        # ---------------------------
        # PATCH → IMAGE aggregation
        # ---------------------------

        num_images = N
        num_patches = P
        num_channels = features.shape[1]

        features = features.reshape(num_images, num_patches * num_channels)

        self.features = {}
        return features


    def fit_multi_cwSaab(self, images):
        # Feature Extraction
        multi_cwSaab = MultiChannelWiseSaab(num_hop=self.num_hop, kernel_sizes=self.kernel_sizes, split_thr=self.split_thr, keep_thr=self.keep_thr)
        multi_cwSaab.fit(images)
        self.multi_cwSaab = multi_cwSaab

    def transform_multi_cwSaab(self, images):
        return self.multi_cwSaab.transform(images)

    def fit_spatial_PCA(self, features, hop):
        #Training Spatial PCA for each Hop
        pca = PCA(n_components=self.spatial_components[hop], svd_solver='full')

        features = np.moveaxis(features, -1, 1)
        features = np.reshape(features.shape[0]*features.shape[1], -1)
        pca.fit(features)
        self.spatial_PCA[hop] = pca

    def transform_spatial_PCA(self, features, hop):
        features = features.reshape(features.shape[0], -1)
        pca = self.spatial_PCA[hop]
        return pca.transform(features)

    def set_all_channel_wise_clf(self):
        self.channel_wise_clf['HopA'] = {}
        for channel in range(len(self.features['HopA'])):
            clf = pickle.load(open("tmp/" + str('0') + '/' + str(channel) + ".pkl", "rb"))
            self.channel_wise_clf['HopA'][channel] = clf

        self.channel_wise_clf['HopB'] = {}
        for channel in range(len(self.features['HopB'])):
            clf = pickle.load(open("tmp/" + str('1') + '/' + str(channel) + ".pkl", "rb"))
            self.channel_wise_clf['HopB'][channel] = clf

        self.channel_wise_clf['HopC'] = {}
        for channel in range(len(self.features['HopC'])):
            clf = pickle.load(open("tmp/" + str('2') + '/' + str(channel) + ".pkl", "rb"))
            self.channel_wise_clf['HopC'][channel] = clf

        if os.path.exists("tmp"):
            shutil.rmtree("tmp")

    def predict_all_channel_wise_clf(self, features):
        prob = []
        for channel, _ in self.selected_channels['HopA']:
            cw_prob = self.predict_channel_wise_clf(self.features['HopA'][channel], 'HopA', channel)
            prob.append(cw_prob)

        for channel, _ in self.selected_channels['HopB']:
            cw_prob = self.predict_channel_wise_clf(self.features['HopB'][channel], 'HopB', channel)
            prob.append(cw_prob)

        for channel, _ in self.selected_channels['HopC']:
            cw_prob = self.predict_channel_wise_clf(self.features['HopC'][channel], 'HopC', channel)
            prob.append(cw_prob)

        prob = np.array(prob)
        return prob.T

    def predict_channel_wise_clf(self, features, hop, channel):
        features = np.array(features)
        # Case 1: (N, H, W)
        if features.ndim == 3:
            flattened_features = features.reshape(features.shape[0], -1)
        # Case 2: (1, N, H, W)
        elif features.ndim == 4 and features.shape[0] == 1:
            flattened_features = features[0].reshape(features.shape[1], -1)
        # Case 3: list
        else:
            flattened_features = np.vstack([f.reshape(1, -1) for f in features])

        clf = self.channel_wise_clf[hop][channel]
        return clf.predict_proba(flattened_features)[:,1]


def fit_all_channel_wise_clf(features, labels, n_jobs=4):
    scores = {'HopA':[], 'HopB':[], 'HopC':[]}

    for channel in range(len(features['HopA'])):
        f1 = fit_channel_wise_clf(features['HopA'][channel], labels, 0, channel)
        scores['HopA'].append((channel, f1))

    for channel in range(len(features['HopB'])):
        f1 = fit_channel_wise_clf(features['HopB'][channel], labels, 1, channel)
        scores['HopB'].append((channel, f1))

    for channel in range(len(features['HopC'])):
        f1 = fit_channel_wise_clf(features['HopC'][channel], labels, 2, channel)
        scores['HopC'].append((channel, f1))

    return scores

def fit_channel_wise_clf(features, labels, hop, channel):
    labels = labels.astype(int)

    features = np.array(features)

    # Case 1: (N, H, W)
    if features.ndim == 3:
        flattened_features = features.reshape(features.shape[0], -1)    

    # Case 2: (1, N, H, W)
    elif features.ndim == 4 and features.shape[0] == 1:
        flattened_features = features[0].reshape(features.shape[1], -1) 

    # Case 3: list of tensors
    else:
        flattened_features = np.vstack([f.reshape(1, -1) for f in features])
    labels = labels.ravel()

    X_train, X_val, y_train, y_val = train_test_split(
        flattened_features,
        labels,
        test_size=0.2,
        stratify=labels,
        random_state=42
    )

    pos = max(1, np.sum(labels == 1))
    neg = max(1, np.sum(labels == 0))

    clf = XGBClassifier(max_depth=1, tree_method='hist', objective='binary:logistic', eval_metric='auc', device='cuda:0',
                        scale_pos_weight=neg / pos)
    # Training
    clf.fit(X_train, y_train)
    # Validation
    val_pred = clf.predict(X_val)
    f1 = f1_score(y_val, val_pred)
    print(f"Hop {hop} Channel {channel} F1: {f1:.4f}")

    if not os.path.exists("tmp/" + str(hop) + '/' + str(channel)):
        os.makedirs("tmp/" + str(hop) + '/' + str(channel))
    pickle.dump(clf, open("tmp/" + str(hop) + '/' + str(channel) + ".pkl", "wb" ))
    return f1







