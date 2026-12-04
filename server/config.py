import yaml
from pathlib import Path

from data_model.registry_dao import RegistryDAO

# Load config once when the module is imported
config_path = 'config.yaml'
with open(config_path, 'r') as f:
    CONFIG = yaml.safe_load(f)

dataset_registry = RegistryDAO(CONFIG['AI']['dataset_registry_path'])
model_registry = RegistryDAO(CONFIG['AI']['model_registry_path'])

DATA_PATH = './dataset'
RAW_DATA_PATH = './raw_data'
MODEL_PATH = './model'
CLIENT_DATASET_PATH = '../client/dataset'
BASE_MODEL = './base_model.pth'


DATA_STORAGE = f'{DATA_PATH}/storage'
DATA_JSON_PATH = f'{DATA_STORAGE}/jsons'
DATA_IMAGE_PATH = f'{DATA_STORAGE}/images'
BATCH_PATH = f'./storage/batch.h5'

DATASET_TYPE = ['server_base', 'honest_client',
                'malicious_client', 'validation', 'test']

MODEL_REGISTRY_PATH = f'{DATA_PATH}/registry.json'
MODEL_VERSION = 'model_{v}'

LOG_INTERVAL = 100  # Log training progress every x batches


# Detection
CONFIDENCE_THRESHOLD = 0.8  # Confidence threshold for IDS
BATCH_REJECTION_THRESHOLD = 0.15  # Batch rejection threshold for IDS
# Batch rejection threshold for anomaly detection
BATCH_REJECTION_THRESHOLD_ANOMALY = 0.2
