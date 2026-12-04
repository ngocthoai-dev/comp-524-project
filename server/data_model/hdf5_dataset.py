import os
import numpy as np
import h5py
import json
import torch
import torchvision
from torch.utils.data import Dataset
from PIL import Image

from config import DATA_IMAGE_PATH, DATA_PATH


class HDF5Dataset(Dataset):
    """ Memory-efficient PyTorch Dataset that reads samples lazily from an HDF5 file and normalizes uint8 pixels on the fly """

    def __init__(self, file_name, transform=None):
        self.file_path = os.path.join(DATA_PATH, f"{file_name}")
        if not os.path.exists(self.file_path):
            raise FileNotFoundError(
                f"HDF5 file '{self.file_path}' not found. Run prepare_data.py first.")

        self.transform = transform

        # Read metadata and dataset length without loading images into memory
        with h5py.File(self.file_path, "r") as hf:
            self.length = len(hf["labels"])
            self.classes = list(hf.attrs["classes"])

        # Initialize the HDF5 file handle to None; it will be opened lazily when needed
        self._hf = None

    def _open_file(self):
        if self._hf is None:
            self._hf = h5py.File(self.file_path, "r")

    def __len__(self):
        return self.length

    def __getitem__(self, idx):
        """ Get a single sample from the dataset to avoid loading the entire dataset into memory """
        self._open_file()
        # Reads only the single requested image
        img = self._hf["images"][idx]
        label_val = int(self._hf["labels"][idx])

        # Apply the transform to the image
        if self.transform:
            # Convert to PIL Image so standard torchvision transforms work seamlessly
            img = Image.fromarray(img)
            img = self.transform(img)

        label = torch.tensor(label_val, dtype=torch.long)
        return img, label


def get_data_from_h5(h5_file):
    with h5py.File(os.path.join(DATA_PATH, h5_file), "r") as hf:
        images = hf["images"][:]
        labels = hf["labels"][:]
        classes = hf.attrs["classes"]
    return images, labels, classes


def extract_h5_to_original_format(h5_file_path, split_name, output_dir):
    """ Extracts images and labels from an HDF5 file and saves them in the original CIFAR-10 format """
    os.makedirs(output_dir, exist_ok=True)

    # Create json file store list of classes
    json_arr = []
    json_name = f'{split_name}.json'

    with h5py.File(h5_file_path, "r") as hf:
        images = hf["images"][:]
        labels = hf["labels"][:]
        classes = hf.attrs["classes"]

        # Save each image in the original format
        for i, (img, label) in enumerate(zip(images, labels)):
            class_name = classes[label]

            # Create a directory for the class if it doesn't exist
            to_path = f'images/{class_name}/'
            class_dir = os.path.join(output_dir, to_path)
            os.makedirs(class_dir, exist_ok=True)

            # Save the image as a PNG file
            img_path = os.path.join(class_dir, f"{split_name}_{i}.png")
            torchvision.utils.save_image(torch.tensor(
                img).permute(2, 0, 1) / 255.0, img_path)

            json_arr.append(
                {"image": f"{split_name}_{i}.png", "label": int(label), "class_name": class_name})

    # Save the json file
    with open(os.path.join(output_dir, json_name), "w") as f:
        json.dump(json_arr, f)

    print(
        f"Extracted {len(images)} images to '{output_dir}' in original format.")
    print()


def convert_array_to_h5(images, labels, classes, output_file):
    """ Converts raw image data to a compressed HDF5 file """
    with h5py.File(output_file, "w") as hf:
        hf.create_dataset(
            "images",
            data=images,
            dtype="uint8",
            chunks=(64, 32, 32, 3),
            compression="gzip",
            compression_opts=4,
        )
        hf.create_dataset(
            "labels",
            data=labels,
            dtype="uint8",
            chunks=(64,),
            compression="gzip",
            compression_opts=4,
        )
        hf.attrs["classes"] = classes


def convert_paths_to_h5(img_paths: list[str], labels: list[int], classes, output_file):
    """ Converts raw image data to a compressed HDF5 file """
    imgs = []
    np_labels = np.array(labels, dtype=np.uint8)

    for i, img_path in enumerate(img_paths):
        # Load the image and convert it to a numpy array
        img = torchvision.io.read_image(os.path.join(
            DATA_IMAGE_PATH, f'{classes[labels[i]]}/{img_path}')).permute(1, 2, 0).numpy()
        imgs.append(img)

    convert_array_to_h5(imgs, np_labels, classes, output_file)
