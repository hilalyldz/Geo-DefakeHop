import numpy as np

from src.models.saab import Saab

class MultiChannelWiseSaab():
    def __init__(self, num_hop=3, kernel_sizes=[2,3,4], split_thr=0.01, keep_thr=0.001):
        self.num_hop = num_hop
        self.kernel_sizes = kernel_sizes
        self.split_thr = split_thr
        self.keep_thr = keep_thr
        self.saabs = {}
        self.energies = {}
        self.features = {}
        self.info = {}
        self.tmp = []


    def fit(self, images):


        if images.ndim == 5:
            N, P, H, W, C = images.shape
            images = images.reshape(N * P, H, W, C)
        self.fit_hop_a(images, self.kernel_sizes[0])
        self.fit_hop_b(images, self.kernel_sizes[1])
        self.fit_hop_c(images, self.kernel_sizes[2])
        self.features = {}
        return self

    def fit_hop_a(self, images, n):
        # creation of the Saab object for PixelHopA
        saab = Saab(kernel_size=n, bias_flag=False)
        saab.fit(images)

        if 'HopA' not in self.saabs:
            self.saabs['HopA'] = []
        if 'HopA' not in self.energies:
            self.energies['HopA'] = []
        if 'HopA' not in self.features:
            self.features['HopA'] = []
        if 'HopA' not in self.info:
            self.info['HopA'] = []

        self.saabs['HopA'].append(saab)
        self.energies['HopA'].append(saab.eigenvalues / sum(saab.eigenvalues))

        n_channels = np.sum(self.energies['HopA'][0] > self.keep_thr)
        output = saab.transform(images, n_channels)

        self.features['HopA'].append(output)
        self.info['HopA'].append((0, 0, n_channels))

    def fit_hop_b(self, images, n):
        saab = Saab(kernel_size=n, bias_flag=False)
        saab.fit(images)

        if 'HopB' not in self.saabs:
            self.saabs['HopB'] = []
        if 'HopB' not in self.energies:
            self.energies['HopB'] = []
        if 'HopB' not in self.features:
            self.features['HopB'] = []
        if 'HopB' not in self.info:
            self.info['HopB'] = []

        self.saabs['HopB'].append(saab)
        energies = saab.eigenvalues / sum(saab.eigenvalues)
        self.energies['HopB'].append(energies)

        n_channels = np.sum(energies > self.keep_thr)
        output = saab.transform(images, n_channels)

        self.features['HopB'].append(output)
        self.info['HopB'].append((0, 0, n_channels))

    def fit_hop_c(self, images, n):
        saab = Saab(kernel_size=n, bias_flag=False)
        saab.fit(images)

        if 'HopC' not in self.saabs:
            self.saabs['HopC'] = []
        if 'HopC' not in self.energies:
            self.energies['HopC'] = []
        if 'HopC' not in self.features:
            self.features['HopC'] = []
        if 'HopC' not in self.info:
            self.info['HopC'] = []

        self.saabs['HopC'].append(saab)
        energies = saab.eigenvalues / sum(
            saab.eigenvalues)
        self.energies['HopC'].append(energies)

        n_channels = np.sum(energies > self.keep_thr)
        output = saab.transform(images, n_channels)

        self.features['HopC'].append(output)
        self.info['HopC'].append((0, 0, n_channels))

    def transform(self, images):

        if images.ndim == 5:
            N, P, H, W, C = images.shape
            images = images.reshape(N * P, H, W, C)
        self.transform_hop_a(images)
        self.transform_hop_b(images)
        self.transform_hop_c(images)
        features = self.features
        self.features = {}
        return features

    def transform_hop_a(self, images):
        if 'HopA' not in self.features:
            self.features['HopA'] = []
        saab = self.saabs['HopA'][0]
        n_channels = self.info['HopA'][0][2]
        output = saab.transform(images, n_channels)
        self.features['HopA'].append(output)

    def transform_hop_b(self, images):
        if 'HopB' not in self.features:
            self.features['HopB'] = []
        saab = self.saabs['HopB'][0]
        n_channels = self.info['HopB'][0][2]
        output = saab.transform(images, n_channels)
        self.features['HopB'].append(output)

    def transform_hop_c(self, images):
        if 'HopC' not in self.features:
            self.features['HopC'] = []
        saab = self.saabs['HopC'][0]
        n_channels = self.info['HopC'][0][2]
        output = saab.transform(images, n_channels)
        self.features['HopC'].append(output)
