import numpy as np
from xgboost import XGBClassifier
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import classification_report, confusion_matrix
import joblib
import os


from src.models.defakeHop import DefakeHop
from src.analysis.analysis import save_real_heatmap, reconstruct_image_from_patches
from src.analysis.plot_table2 import visualize_table2
from src.analysis.frequency_analysis import compute_channel_response, plot_frequency_response
from src.analysis.real_fake_difference_map import compute_difference_map




class Ensemble():
    def __init__(self, num_frames=6):
        self.num_frames = num_frames
        self.defakeHop = {}
        self.classifier = None
        self.features = {}
        self.labels = None
        self.names = None
        self.predict_features = None
        self.predict_labels = {}
        self.predict_names = None
        self.predict_images = None

    def fit(self, images, labels, image_names, multi_cwSaab_parm):
        # Feed the data to generate features for training
        if len(self.defakeHop) == 0:
            self.labels = labels
            self.names = image_names
        defakehop = DefakeHop(**multi_cwSaab_parm)
        features = defakehop.fit(images, labels)
        self.defakeHop = defakehop
        self.features = features
        print('FeatureShape', features.shape, flush=True)
        return self

    def predict(self, images, image_names, labels=None):
        if self.predict_names == None:
            self.predict_names = image_names
        self.predict_images = images
        if labels is not None:
            self.labels = labels
        self.predict_features = self.defakeHop.predict(images)

    def train_classifier(self, folds=4, param_comb=20, clean=True):
        RESULTS_DIR = os.path.join(PROJECT_ROOT, "results")
        MODEL_DIR = os.path.join(RESULTS_DIR, "models")

        os.makedirs(MODEL_DIR, exist_ok=True)
        features = self.features
        labels = self.labels
        image_names = self.names
        params = {
            'min_child_weight': [1, 2, 3, 5, 7, 11, 13, 17, 19, 23],
            'gamma': [0.5, 1, 1.5, 2, 5],
            'subsample': [0.6, 0.8, 1],
            'colsample_bytree': [0.6, 0.8, 1],
            'max_depth': [6]
        }
        labels = labels.astype(int)

        clf = XGBClassifier(n_estimators=100, learning_rate=0.2, eval_metric='auc', objective='binary:logistic',
                            tree_method='hist', device='cuda:0',
                            scale_pos_weight=(len(labels[labels == 0]) / len(labels[labels == 1])))
        skf = StratifiedKFold(n_splits=folds, shuffle=True, random_state=0)
        #clf = RandomizedSearchCV(xgb, param_distributions=params, n_iter=param_comb, scoring='roc_auc', n_jobs=8,
        #                        cv=skf.split(features, labels), random_state=1001)
        clf.fit(features, labels)
        self.classifier = clf
        joblib.dump(clf, os.path.join(MODEL_DIR, "trained_xgb_model.pkl"))
        print("✅ Model saved to model/trained_xgb_model.pkl")
        # settings control should be ended here
        print(self.classifier)

        joblib.dump(self.defakeHop, os.path.join(MODEL_DIR, "trained_defakehop.pkl"))
        print("✅ DefakeHop model saved to model/trained_defakehop.pkl")

        prob = clf.predict_proba(features)[:, 1]
        if clean:
            self.clean_buffer()
        return prob, image_names

    def predict_classifier(self, clean=True):
        # Feed the data to generate features for prediction
        features = self.predict_features
        image_names = self.predict_names
        prob = self.classifier.predict_proba(features)[:,1]

        pred = (prob > 0.5).astype(int)
        for i in range(len(self.predict_images)):
            patch_probs = self.defakeHop.patch_probs[i]

            pred_label = pred[i]
            gt_label = self.labels[i]
            probability = prob[i]
            image_name = self.predict_names[i]
            patches = self.predict_images[i]

            image = reconstruct_image_from_patches(patches)

            save_real_heatmap(
                image,
                patch_probs,
                pred_label,
                gt_label,
                probability,
                image_name
            )

        if clean:
            self.clean_buffer()
        return prob, image_names

    def clean_buffer(self):
        # Clean the buffer
        self.features = {}
        self.labels = None
        self.predict_features = {}
        self.names = None
        self.predict_names = None



if __name__ == "__main__":
    
    print("Starting model training...\n", flush=True)
    model = Ensemble(num_frames=6)
    multi_cwSaab_parm = dict(num_hop=3, kernel_sizes=[2,3,4], split_thr=0.01, keep_thr=0.01, max_channels=[10,10,10], spatial_components=[0.9,0.9,0.9], n_jobs=4)

    PROJECT_ROOT = os.path.dirname(os.path.dirname(__file__))

    # Loading of the training dataset
    path = os.path.join(PROJECT_ROOT, "data_files", "train_small.npz")
    data = np.load(path)
    train_images = data['patches']
    train_image_names = data['image_names']
    train_labels = data['labels']
    print('Train image shape',train_images.shape, flush='True')
    # Loading of the test dataset
    path = os.path.join(PROJECT_ROOT, "data_files", "test_small.npz")
    data = np.load(path)
    test_images = data['patches']
    test_image_names = data['image_names']
    test_labels = data['labels']
    print("Data was loaded.\n", flush=True)
    model.fit(train_images, train_labels, train_image_names, multi_cwSaab_parm)
    train_prob, train_image_names = model.train_classifier()
    model.predict(test_images, test_image_names, test_labels)
    prob, names = model.predict_classifier()
    pred = (prob > 0.5).astype(int)
    print("Generating Hop heatmaps...")
    saab_features = model.defakeHop.transform_multi_cwSaab(test_images)
    visualize_table2(
        test_images,
        test_labels,
        saab_features,
        pred,
        prob
    )
    print("Running frequency analysis...")
    for hop in ["HopA","HopB","HopC"]:
        real_mean, fake_mean = compute_channel_response(
            saab_features,
            test_labels,
            hop
        )
        plot_frequency_response(
            real_mean,
            fake_mean,
            hop
        )
    print("Generating Fake-Real Difference Maps...")
    compute_difference_map(
        test_images,
        test_labels,
        saab_features
    )
    target_names = ['Fake', 'Real']
    classification_report = classification_report(test_labels, pred, target_names= target_names)
    confusion_matrix = confusion_matrix(test_labels, pred)
    print(f"Classification report:\n{classification_report}")
    print(f"Confusion matrix:\n{confusion_matrix}")