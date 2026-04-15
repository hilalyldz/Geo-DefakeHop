import numpy as np
import cv2
import os


def patch_extractor(path, output_dir, patch_size = 16):
    os.makedirs(output_dir, exist_ok=True)
    classes = ['real', 'fake']
    phases = ['train', 'test']


    for phase in phases:
        all_patches = []
        all_image_names = []
        all_labels = []
        folder = 'satellite'



        for class_name in classes:
            image_names = os.listdir(os.path.join(path, class_name, folder, phase))
            labels = []


            if class_name == 'real':
                label = 1
            else:
                label = 0

            for image_name in image_names:
                patches = []
                img = cv2.imread(os.path.join(path, class_name,folder, phase, image_name))

                if img is None:
                    print(f"Failed to read image {image_name}")
                    continue

                img = cv2.resize(img, (256, 256), interpolation=cv2.INTER_AREA)
                h, w, _ = img.shape
                ph, pw = patch_size, patch_size

                for y in range(0, h, ph):
                    for x in range(0, w, pw):
                        patch = img[y:y+ph, x:x+pw]
                        if patch.shape == (ph, pw, 3):
                            patches.append(patch)

                labels.append(label)# All labels same for the patches of an image with the image ???

                if len(patches) == 256:
                    all_patches.append(patches)
                    all_image_names.append(image_name)
                    all_labels.append(label)
                else:
                    print(f"Failed to read image {image_name}")


        all_patches = np.array(all_patches)
        all_image_names = np.array(all_image_names)
        all_labels = np.array(all_labels)
        np.savez_compressed("data_files/"+ phase + '.npz', patches=all_patches, image_names=all_image_names, labels=all_labels)




if __name__ == '__main__':
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--input_dir", type=str, required=True, help="Path to dataset root")
    parser.add_argument("--output_dir", type=str, default="data_files", help="Output directory")

    args = parser.parse_args()

    patch_extractor(args.input_dir, args.output_dir, patch_size=16)




