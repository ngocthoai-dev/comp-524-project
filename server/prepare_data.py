import json
import os
import numpy as np
import torchvision

from config import BASE_MODEL, BATCH_PATH, CLIENT_DATASET_PATH, CONFIG, DATA_IMAGE_PATH, DATA_JSON_PATH, DATA_PATH, DATA_STORAGE, DATASET_TYPE, RAW_DATA_PATH, dataset_registry, model_registry
from data_model.hdf5_dataset import extract_h5_to_original_format, convert_array_to_h5, convert_paths_to_h5


_classes = []
_registry = dataset_registry


def get_class_names(force_reload=False):
    """ Returns the class names for CIFAR-10 dataset """
    # Load the HDF5 file to read class names
    global _classes
    if force_reload or not _classes:
        full_dataset = _fetch_raw_dataset()
        _classes = full_dataset.classes

    return _classes


def save_image_to_storage_and_learn(files, labels):
    """ Save uploaded images to the storage directory and update the json """
    os.makedirs(DATA_STORAGE, exist_ok=True)
    os.makedirs(DATA_JSON_PATH, exist_ok=True)
    from train import incremental_learn

    batch_min = CONFIG["AI"].get("batch_min", 1000)

    # Load the active batch from the registry
    active_batch = _registry.get_version(_registry.get_active_version())
    active_json = []
    if active_batch is not None:
        with open(os.path.join(DATA_JSON_PATH, active_batch["path"]), "r") as f:
            active_json = json.load(f)

        if active_json is None:
            active_json = []

    if len(active_json) > batch_min:
        active_json = []  # Reset the active batch if it exceeds the threshold

    classes = get_class_names()
    # Save each uploaded image to the storage directory and update the json
    for i, f in enumerate(files):
        label = int(labels[i])
        class_name = classes[label]
        os.makedirs(os.path.join(DATA_IMAGE_PATH,
                    f'{class_name}'), exist_ok=True)
        filename = f"{len(active_json) + i}_{f.filename}"
        filepath = os.path.join(DATA_IMAGE_PATH, f'{class_name}/{filename}')
        f.save(filepath)  # Save to storage images

        active_json.append({"image": filename, "label": label})

    # If the number of images in the active batch exceeds the threshold, create a new batch and perform incremental learning
    if len(active_json) > batch_min:
        # Create a new h5 file for incremental learning
        all_images = [pair["image"] for pair in active_json]
        all_labels = [pair["label"] for pair in active_json]
        convert_paths_to_h5(all_images, all_labels, classes,
                            output_file=os.path.join(DATA_PATH, BATCH_PATH))

        active_version = model_registry.get_active_version()
        active_model = model_registry.get_version(active_version)
        if active_model is None:
            raise FileNotFoundError(
                f"Base model '{BASE_MODEL}' not found. Run train() first.")

        load_model = active_model["path"]
        next_model = f"{model_registry.get_new_version_name()}.pth"
        incremental_learn(load_model=load_model, save_model=next_model)

        next_batch = f"{_registry.get_new_version_name()}.json"
        _registry.add_new_version(path=next_batch)

    active_batch = _registry.get_version(_registry.get_active_version())
    with open(os.path.join(DATA_JSON_PATH, active_batch["path"]), "w") as f:
        json.dump(active_json, f)

    print(
        f"Saved {len(files)} images to '{DATA_IMAGE_PATH}' and updated '{active_batch['path']}'")
    print()


# region Dataset Splitting Functions
def _fetch_raw_dataset():
    """ Downloads CIFAR-10 dataset """

    # Create the data directory if it doesn't exist
    os.makedirs(DATA_PATH, exist_ok=True)
    print("Fetching raw CIFAR-10 dataset...")

    # Download the CIFAR-10 dataset using torchvision.datasets.CIFAR10
    full_dataset = torchvision.datasets.CIFAR10(
        root=RAW_DATA_PATH, train=True, download=True)

    return full_dataset


def _fetch_test_dataset():
    """ Downloads CIFAR-10 test dataset """

    # Create the data directory if it doesn't exist
    os.makedirs(DATA_PATH, exist_ok=True)
    print("Fetching raw CIFAR-10 test dataset...")

    # Download the CIFAR-10 test dataset using torchvision.datasets.CIFAR10
    test_dataset = torchvision.datasets.CIFAR10(
        root=RAW_DATA_PATH, train=False, download=True)

    return test_dataset


def _save_and_split_base_dataset(seed=42):
    """
        Splits the dataset into 5 parts and saves them as compressed HDF5 (hierarchical data format) files:
        - server_base
        - honest_client
        - malicious_client
        - validation
    """

    # Fetch the raw CIFAR-10 dataset
    full_dataset = _fetch_raw_dataset()
    # uint8 numpy array dimensions: (n_samples, width, height, channels)
    all_images = full_dataset.data
    all_labels = np.array(full_dataset.targets, dtype=np.uint8)
    classes = full_dataset.classes

    # Shuffle and split
    rng = np.random.default_rng(seed)
    indices = rng.permutation(len(all_images))

    n = len(all_images)
    base = int(0.60 * n)
    splits = {
        DATASET_TYPE[0]: indices[0: base],
        DATASET_TYPE[1]: indices[base: base + int(0.10 * n)],
        DATASET_TYPE[2]: indices[base + int(0.10 * n): base + int(0.20 * n)],
        DATASET_TYPE[3]: indices[base + int(0.20 * n):],
    }

    # Save each split as a compressed HDF5 file
    print(f"Saving compressed uint8 HDF5 files to '{DATA_PATH}/':")
    for name, idx in splits.items():
        file_path = os.path.join(DATA_PATH, f"{name}.h5")

        convert_array_to_h5(
            all_images[idx], all_labels[idx], classes, file_path)

        size_mb = os.path.getsize(file_path) / (1024 * 1024)
        print(f"  - {file_path}: {len(idx)} images ({size_mb:.2f} MB)")
    print()


def _save_test_dataset():
    """ Saves the CIFAR-10 test dataset as a compressed HDF5 file """

    # Fetch the raw CIFAR-10 test dataset
    test_dataset = _fetch_test_dataset()
    all_images = test_dataset.data
    all_labels = np.array(test_dataset.targets, dtype=np.uint8)
    classes = test_dataset.classes

    # Save the test dataset as a compressed HDF5 file
    file_path = os.path.join(DATA_PATH, "test.h5")
    convert_array_to_h5(all_images, all_labels, classes, file_path)

    size_mb = os.path.getsize(file_path) / (1024 * 1024)
    print(
        f"Saved compressed uint8 HDF5 test dataset to '{file_path}': {len(all_images)} images ({size_mb:.2f} MB)")
    print()
# endregion Dataset Splitting Functions


if __name__ == "__main__":
    _save_and_split_base_dataset()
    _save_test_dataset()

    for split_name in [DATASET_TYPE[1], DATASET_TYPE[2]]:
        h5_file_path = os.path.join(DATA_PATH, f"{split_name}.h5")
        output_dir = CLIENT_DATASET_PATH
        extract_h5_to_original_format(h5_file_path, split_name, output_dir)
