import os
import time
import torch
from torch.utils.data import DataLoader
import torchvision.transforms as transforms

from config import BASE_MODEL, MODEL_PATH, model_registry
from data_model.hdf5_dataset import HDF5Dataset
from train import DEVICE, CNNModel


test_transform = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize((0.4914, 0.4822, 0.4465), (0.2023, 0.1994, 0.2010)),
])


def evaluate_model(model_file=BASE_MODEL):
    """ Evaluates the saved model strictly on 'test.h5' (10% holdout split) """
    model_path = os.path.join(MODEL_PATH, f"{model_file}")
    if not os.path.exists(model_path):
        raise FileNotFoundError(
            f"Model file '{model_path}' not found")

    test_dataset = HDF5Dataset("test.h5", test_transform)
    test_loader = DataLoader(test_dataset, batch_size=256, shuffle=False)

    model: CNNModel = CNNModel().to(DEVICE)
    model.load_state_dict(torch.load(model_path, map_location=DEVICE))
    model.eval()

    # Evaluate
    correct = 0
    total = 0

    start_time = time.perf_counter()

    with torch.no_grad():
        for images, labels in test_loader:
            images, labels = images.to(DEVICE), labels.to(DEVICE)
            outputs = model(images)
            predictions = outputs.argmax(dim=1)
            correct += (predictions == labels).sum().item()
            total += labels.size(0)

    accuracy = 100.0 * correct / total

    elapsed_sec = time.perf_counter() - start_time

    print(
        f"Test Accuracy: {accuracy:.2f}% ({correct}/{total}) in {elapsed_sec:.2f} seconds on model '{model_file}'")


if __name__ == "__main__":
    # Parse command-line arguments to determine which model to evaluate (default is latest active model)
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument('--model', '-m', nargs='?',
                        const=1, default=None, type=str, help='Path to the model file to evaluate. If not provided, evaluates the latest active model.')
    args = parser.parse_args()

    if args.model:
        evaluate_model(model_file=args.model)
    else:
        active_model = model_registry.get_version(
            model_registry.get_active_version())
        metrics = evaluate_model(active_model["path"])
