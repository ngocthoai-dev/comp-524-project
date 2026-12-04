import os
import time
import torch
import torch.nn as nn
import torch.optim as optim
import torchvision.models as models
import torchvision.transforms as transforms
from torch.utils.data import ConcatDataset, DataLoader, Subset
from torch.utils.data import DataLoader

from data_model.hdf5_dataset import HDF5Dataset
from prepare_data import get_class_names
from config import BASE_MODEL, BATCH_PATH, DATASET_TYPE, LOG_INTERVAL, MODEL_PATH, model_registry

# Set the device to GPU if available, else MPS if MPS is available, otherwise use CPU
DEVICE = torch.device("cuda" if torch.cuda.is_available(
) else "mps" if torch.backends.mps.is_available() else "cpu")

_transform = transforms.Compose([
    transforms.RandomCrop(32, padding=4),
    transforms.RandomHorizontalFlip(),
    transforms.ToTensor(),
    transforms.Normalize((0.4914, 0.4822, 0.4465), (0.2023, 0.1994, 0.2010)),
])

_registry = model_registry


def train(epochs=5, lr=0.001, batch_size=64, model_path=BASE_MODEL):
    """ Trains the initial clean baseline model from scratch using 'server_base.h5' and validates against 'validation.h5' """
    print("Training baseline model on 'server_base.h5'...")

    os.makedirs(MODEL_PATH, exist_ok=True)

    # Fetch the training and validation datasets
    train_dataset = HDF5Dataset(f"{DATASET_TYPE[0]}.h5", _transform)
    val_dataset = HDF5Dataset(f"{DATASET_TYPE[3]}.h5", _transform)

    train_loader = DataLoader(
        train_dataset, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=256, shuffle=False)

    model = CNNModel().to(DEVICE)
    history = _run_epochs(model, train_loader,
                          val_loader, epochs=epochs, lr=lr)

    save_path = os.path.join(MODEL_PATH, f"{model_path}")
    _save_model(model, model_path=f"{model_path}")
    print(f"Model saved to '{save_path}'.")
    print()
    return {"status": "trained", "history": history}


def incremental_learn(
    epochs=2,
    lr=0.0002,
    batch_size=64,
    replay_ratio=0.15,
    freeze_backbone=True,
    load_model=BASE_MODEL,
    save_model=BASE_MODEL,
):
    """
    Incrementally updates the saved ResNet-18 model with a newly received .h5 dataset. And using backbone freezing and experience replay.
    """
    batch_dataset = HDF5Dataset(BATCH_PATH, _transform)
    load_path = os.path.join(MODEL_PATH, f"{load_model}")
    save_path = os.path.join(MODEL_PATH, f"{save_model}")
    if not os.path.exists(load_path):
        raise FileNotFoundError(
            f"Base model '{load_path}' not found. Run train() first.")

    model = CNNModel().to(DEVICE)
    model.load_state_dict(torch.load(load_path, map_location=DEVICE))

    # Freeze early ResNet layers (conv1 -> layer3); only train layer4 and fc
    if freeze_backbone:
        for name, param in model.model.named_parameters():
            if not (name.startswith("layer4") or name.startswith("fc")):
                param.requires_grad = False

    # Mix new .h5 data with a replay slice from base dataset to prevent forgetting
    if replay_ratio > 0:
        base_dataset = HDF5Dataset(f"{DATASET_TYPE[0]}.h5", _transform)
        replay_size = int(len(base_dataset) * replay_ratio)
        replay_indices = torch.randperm(len(base_dataset))[
            :replay_size].tolist()
        replay_subset = Subset(base_dataset, replay_indices)
        combined_dataset = ConcatDataset([batch_dataset, replay_subset])
    else:
        combined_dataset = batch_dataset

    train_loader = DataLoader(
        combined_dataset, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(HDF5Dataset(f"{DATASET_TYPE[3]}.h5", _transform),
                            batch_size=256, shuffle=False)

    history = _run_epochs(model, train_loader, val_loader,
                          epochs=epochs, lr=lr, freeze_backbone=freeze_backbone)

    _save_model(model, model_path=f"{save_model}")
    print(f"Incrementally updated model saved to '{save_path}'")
    print()
    return {"status": "incrementally_updated", "history": history}


def _save_model(model, model_path=BASE_MODEL):
    """ Saves the model to disk and registry """
    _registry.add_new_version(path=f"{model_path}")
    torch.save(model.state_dict(), os.path.join(MODEL_PATH, f"{model_path}"))


class CNNModel(nn.Module):
    def __init__(self):
        """ Initializes a CNN model

        Args:
            pretrained (bool, optional): Whether to initialize the model with pretrained weights. Defaults to False.
        """
        super().__init__()
        # Load ResNet model 18 (or 34 / 50)

        self.model = models.resnet18(weights=None, num_classes=len(
            get_class_names()))

        # Adapt first conv layer for 32x32 CIFAR-10 images (3x3 kernel, stride 1, no downsampling)
        self.model.conv1 = nn.Conv2d(
            3, 64, kernel_size=3, stride=1, padding=1, bias=False)
        # Remove the initial 7x7 maxpool so 32x32 feature maps aren't shrunk prematurely
        self.model.maxpool = nn.Identity()

        # Replace the 1000-class ImageNet head with a 10-class CIFAR-10 head
        in_features = self.model.fc.in_features
        self.model.fc = nn.Linear(in_features, len(get_class_names()))

    def forward(self, x):
        return self.model(x)


def _validate(model, val_loader, criterion):
    """ Evaluates loss and accuracy on validation.h5. """
    model.eval()
    val_loss, correct, total = 0.0, 0, 0

    with torch.no_grad():
        for images, labels in val_loader:
            images, labels = images.to(DEVICE), labels.to(DEVICE)
            outputs = model(images)
            val_loss += criterion(outputs, labels).item()
            _, predicted = torch.max(outputs, 1)
            total += labels.size(0)
            correct += (predicted == labels).sum().item()

    return round(val_loss / len(val_loader), 4), round(100.0 * correct / total, 2)


def _run_epochs(model, train_loader, val_loader, epochs, lr, freeze_backbone=False):
    """ Runs the training loop for the specified number of epochs, returning a history of loss and accuracy """
    criterion = nn.CrossEntropyLoss()  # Define the loss function
    optimizer = optim.SGD(model.parameters(), lr=lr,
                          momentum=0.9, nesterov=False)
    # optimizer = optim.Adam(model.parameters(), lr=lr)  # Define the optimizer
    history = []

    total_batches = len(train_loader)
    total_start = time.perf_counter()

    for epoch in range(epochs):
        # Print a message for each epoch
        print(f"Starting epoch {epoch + 1}/{epochs}")

        epoch_start = time.perf_counter()
        model.train()  # Set the model to training mode

        # Keep frozen BatchNorm layers in eval() mode so global running stats stay intact
        if freeze_backbone:
            for name, module in model.model.named_modules():
                if isinstance(module, nn.BatchNorm2d) and not name.startswith("layer4"):
                    module.eval()

        running_loss = 0.0  # Initialize running loss for the epoch
        correct = 0
        total = 0

        # Iterate over the training data
        for batch_idx, (images, labels) in enumerate(train_loader, start=1):
            images, labels = images.to(DEVICE), labels.to(DEVICE)

            # Zero the gradients, perform a forward pass, compute the loss, backpropagate, and update the weights
            optimizer.zero_grad()
            outputs = model(images)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()

            running_loss += loss.item()
            _, predicted = outputs.max(1)
            total += labels.size(0)
            correct += predicted.eq(labels).sum().item()

            # Log training progress at specified batch intervals or at the end of the epoch
            if batch_idx % LOG_INTERVAL == 0 or batch_idx == total_batches:
                elapsed_so_far = time.perf_counter() - epoch_start
                avg_batch_loss = running_loss / batch_idx
                print(
                    f"  [Epoch {epoch+1}/{epochs} | Batch"
                    f" {batch_idx}/{total_batches}] Running Loss: {avg_batch_loss:.4f}"
                    f" | Accuracy: {100.*correct/total:.2f}%"
                    f" | Elapsed: {elapsed_so_far:.2f}s"
                )

        # Calculate average training loss for the epoch
        train_loss = round(running_loss / len(train_loader), 4)
        val_loss, val_acc = _validate(model, val_loader, criterion)

        epoch_duration = round(time.perf_counter() - epoch_start, 2)

        # Store the epoch statistics in a dictionary and append to history
        stats = {
            "epoch": epoch + 1,
            "train_loss": train_loss,
            "val_loss": val_loss,
            "val_accuracy_pct": val_acc,
        }
        history.append(stats)
        print(
            f"--> Epoch {epoch+1}/{epochs} Complete in {epoch_duration:.2f}s | "
            f"Train Loss: {train_loss} | Val Loss: {val_loss} | Val Acc: {val_acc}%"
        )

    total_duration = round(time.perf_counter() - total_start, 2)
    print(f"\nAll {epochs} epochs finished in {total_duration:.2f}s.")

    return history


if __name__ == "__main__":
    print(train(epochs=50))
