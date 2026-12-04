import io
import os
import numpy as np
import torch
from PIL import Image
import torch.nn.functional as F

from config import BASE_MODEL, BATCH_REJECTION_THRESHOLD, CONFIDENCE_THRESHOLD, MODEL_PATH
from test import test_transform
from train import DEVICE, CNNModel
from data_model.hdf5_dataset import get_data_from_h5


def images_to_tensor(images):
    """ Converts a list of uploaded images into a single 4D tensor (N, 3, 32, 32) """
    tensor_list = []
    for file in images:
        if not file or file.filename == "":
            continue

        # Reset pointer to start of stream in case it was already read
        file.seek(0)
        raw_bytes = file.read()

        # Read raw bytes -> PIL RGB Image -> Preprocessed Tensor (3, 32, 32)
        img = Image.open(io.BytesIO(raw_bytes)).convert("RGB")
        tensor_list.append(test_transform(img))

    if not tensor_list:
        return None

    # Stack list of PIL images into a single 4D tensor: (N, 3, 32, 32)
    return torch.stack(tensor_list).to(DEVICE)


def cal_detection_rate(poison_mask, claimed_tensor):
    # load malicious_client.h5 dataset as true_labels
    """ Computes exact Poison Detection Rate (TPR) and False Positive Rate (FPR) when original clean labels (`true_labels`) are provided for evaluation """
    _, true_labels, _ = get_data_from_h5("malicious_client.h5")
    true_tensor = torch.as_tensor(
        true_labels, dtype=torch.long, device=claimed_tensor.device)

    # Ground-truth mask of samples whose labels were actually flipped (e.g., 0 or 2 -> 1)
    is_actually_poisoned = true_tensor != claimed_tensor
    is_actually_clean = ~is_actually_poisoned

    tp = int((poison_mask & is_actually_poisoned).sum().item())  # Caught poison
    fn = int((~poison_mask & is_actually_poisoned).sum().item())  # Missed poison
    fp = int((poison_mask & is_actually_clean).sum().item())  # False alarm
    tn = int((~poison_mask & is_actually_clean).sum().item())  # Kept clean

    detection_rate = (tp / (tp + fn) * 100) if (tp + fn) > 0 else 0.0
    false_positive_rate = (fp / (fp + tn) * 100) if (fp + tn) > 0 else 0.0

    return {
        "actual_poison_count": tp + fn,
        "caught_poison_tp": tp,
        "detection_rate": round(detection_rate, 2),
        "false_positive_rate": round(false_positive_rate, 2),
    }


def detect(images, labels, model_file=BASE_MODEL):
    """ Detect anomalies in the uploaded images using the saved model """
    model_path = os.path.join(MODEL_PATH, f"{model_file}")
    if not os.path.exists(model_path):
        raise FileNotFoundError(
            f"Model file '{model_path}' not found")

    # Convert labels to numpy array for consistency
    labels = np.array(labels, dtype=np.uint8)

    model = CNNModel().to(DEVICE)
    model.load_state_dict(torch.load(model_path, map_location=DEVICE))
    model.eval()

    # Stack list of PIL images into a single 4D tensor: (N, 3, 32, 32)
    img_tensor = images_to_tensor(images)
    claimed_tensor = torch.tensor(
        labels, dtype=torch.long, device=DEVICE)

    # Single vectorized forward pass across the entire list
    with torch.no_grad():
        logits = model(img_tensor)
        probs = F.softmax(logits, dim=1)  # Shape: (N, 10)
        confidences, pred_indices = torch.max(probs, dim=1)  # Shape: (N,)

    # Vectorized AI-IDS Detection Mask
    # Poisoned = model disagrees with client label AND model confidence >= threshold
    mismatch_mask = pred_indices != claimed_tensor
    high_conf_mask = confidences >= CONFIDENCE_THRESHOLD
    poison_mask = mismatch_mask & high_conf_mask
    clean_mask = ~poison_mask

    total_count = len(images)
    poison_count = int(poison_mask.sum().item())
    clean_count = int(clean_mask.sum().item())
    poison_rate = round(poison_count / total_count, 4)

    # Batch-level Decision: If >threshold of the batch is poisoned, drop the whole batch as a coordinated attack
    batch_accepted = poison_rate <= BATCH_REJECTION_THRESHOLD

    print({
        "batch_accepted": batch_accepted,
        "total_received": total_count,
        "clean_count": clean_count,
        "poison_rate": round(poison_rate * 100, 2),
    })
    print(cal_detection_rate(poison_mask, claimed_tensor))
    print()
