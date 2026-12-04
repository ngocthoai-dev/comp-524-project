import os
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Subset

from config import BASE_MODEL, BATCH_REJECTION_THRESHOLD_ANOMALY, DATASET_TYPE, MODEL_PATH
from train import DEVICE, CNNModel
from data_model.hdf5_dataset import HDF5Dataset
from guard.ai_ids import cal_detection_rate, images_to_tensor


class KNNDetector:
    """ Feature-space kNN anomaly detector for ResNet-18. Detects both label-flipping poisoning and out-of-distribution (OOD) inputs """

    def __init__(self, model, device="cpu", k=15):
        self.device = device
        self.k = k
        self.model = model.to(device)
        self.model.eval()

        # Extract penultimate 512-d layer before `fc`
        self.feature_extractor = nn.Sequential(
            *list(self.model.model.children())[:-1])
        self.ref_embeddings = None  # Shape: (M, 512)
        self.ref_labels = None  # Shape: (M,)

    @torch.no_grad()
    def _extract_embeddings(self, img_tensors):
        """ Converts uint8/float32 and NHWC/NCHW tensors into L2-normalized (N, 512) float32 embeddings """
        self.feature_extractor.eval()
        img_tensors = img_tensors.to(self.device)

        # Fix channel order: (N, 32, 32, 3) -> (N, 3, 32, 32)
        if img_tensors.ndim == 4 and img_tensors.shape[-1] == 3:
            img_tensors = img_tensors.permute(0, 3, 1, 2).contiguous()

        # Convert uint8 (MPSByteType) -> float32 (MPSFloatType) & normalize to [-1, 1]
        if img_tensors.dtype == torch.uint8:
            img_tensors = (img_tensors.float() / 255.0 - 0.5) / 0.5
        else:
            img_tensors = img_tensors.float()

        feats = self.feature_extractor(img_tensors)
        feats = torch.flatten(feats, start_dim=1)  # (N, 512)
        return F.normalize(feats, p=2, dim=1)

    @torch.no_grad()
    def fit(self, base_dataset, max_ref_samples=5000, batch_size=256):
        """ Builds the clean reference embedding bank from verified training data """
        if len(base_dataset) > max_ref_samples:
            indices = torch.randperm(len(base_dataset))[
                :max_ref_samples].tolist()
            base_dataset = Subset(base_dataset, indices)

        loader = DataLoader(
            base_dataset, batch_size=batch_size, shuffle=False)
        emb_list, label_list = [], []

        for imgs, labels in loader:
            emb_list.append(self._extract_embeddings(imgs))
            label_list.append(labels.to(self.device))

        self.ref_embeddings = torch.cat(emb_list, dim=0)  # (M, 512)
        self.ref_labels = torch.cat(label_list, dim=0)  # (M,)
        print(
            f"Euclidean kNN Reference Bank initialized with {len(self.ref_labels)} samples.")

    @torch.no_grad()
    def inspect_batch(self, img_tensor, claimed_tensor, neighbor_agreement_min=0.15, dominant=0.50):
        """ Inspects a batch of images using mean Euclidean distance """
        if self.ref_embeddings is None:
            raise RuntimeError(
                "Call fit() with clean data before inspect_batch().")

        query_embs = self._extract_embeddings(img_tensor)  # (N, 512)

        # Pairwise Euclidean distance & top-k nearest neighbors
        dists = torch.cdist(query_embs, self.ref_embeddings, p=2)
        _, top_idx = torch.topk(dists, k=self.k, dim=1, largest=False)
        neighbor_labels = self.ref_labels[top_idx]  # (N, k)

        # Neighbor vote counting across 10 classes
        votes = F.one_hot(neighbor_labels, num_classes=10).sum(dim=1)
        dom_counts, mode_labels = torch.max(votes, dim=1)

        # Compute agreement metrics for each query image
        claimed_agree = (neighbor_labels ==
                         claimed_tensor.unsqueeze(1)).float().mean(dim=1)
        dom_agree = dom_counts.float() / self.k

        # Flag poison where neighbors reject claimed label & favor another class
        poison_mask = ((mode_labels != claimed_tensor) & (
            claimed_agree < neighbor_agreement_min) & (dom_agree >= dominant))
        clean_mask = ~poison_mask

        total_count = len(img_tensor)
        clean_count = int(clean_mask.sum().item())
        poison_count = int(poison_mask.sum().item())
        poison_rate = poison_count / total_count

        batch_accepted = poison_rate <= BATCH_REJECTION_THRESHOLD_ANOMALY

        report = {
            "batch_accepted": batch_accepted,
            "total_received": total_count,
            "clean_count": clean_count,
            "poison_rate": round(poison_rate * 100, 2),
        }
        report.update(cal_detection_rate(poison_mask, claimed_tensor))
        return report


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
    claimed_tensor = torch.tensor(labels, dtype=torch.long, device=DEVICE)

    knn_detector = KNNDetector(model, device=DEVICE, k=15)
    knn_detector.fit(HDF5Dataset(
        f"{DATASET_TYPE[0]}.h5"), max_ref_samples=5000)

    report = knn_detector.inspect_batch(
        img_tensor, claimed_tensor, neighbor_agreement_min=0.40)
    print(report)
    print()
