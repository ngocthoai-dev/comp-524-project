# Project Title

<a id="readme-top"></a>

Image Classification Server with Security Features.

<!-- TABLE OF CONTENTS -->
<details>
  <summary>Table of Contents</summary>
  <ol>
    <li>
      <a href="#description">About The Project</a>
      <ul>
        <li><a href="#built-with">Built With</a></li>
      </ul>
    </li>
    <li>
      <a href="#getting-started">Getting Started</a>
      <ul>
        <li><a href="#layout">Layout</a></li>
        <li><a href="#installation">Installation</a></li>
      </ul>
    </li>
    <li><a href="#usage">Usage</a></li>
  </ol>
</details>

## Description

- CIFAR dataset image classification.
- Receives images from the client and stores them in a database.
  - Batch uploads of images
  - Incremental learning of new batches of images
- Implements security features to protect the images and the classification process.
  - Firewall
  - Anomaly detection
  - AI-Based IDS
- Performs image classification using a pre-trained model.

### Built With

- Python 3.12
- PyTorch
- Torchvision
- Flask
- Pillow
- H5Py
- PyYAML

<p align="right">(<a href="#readme-top">back to top</a>)</p>

## Getting Started

### Layout

```_
.
├── ...
├── dataset
│   ├── .h5                   # original h5 files from CIFAR dataset
│   ├── storage
│       ├── images
│           └── .png          # all images in png format
│       ├── jsons
│           └── .json         # each version of json file with image paths and labels
│       └── batch.h5          # latest h5 file for incremental learning
│   └── registry.json         # registry file of active h5 and versions of json
├── model
│   ├── .pth                  # pre-trained model files
│   └── registry.json         # registry file of active model and versions of models
├── raw_data                  # raw CIFAR data folder
│   └──
├── data_model
│   ├── hdf5_dataset.py       # HDF5Dataset, h5-images conversion
│   └── registry_dao.py       # registry file management
├── guard
│   ├── ai_ids.py             # AI-based Intrusion Detection System
│   └── anomaly_detection.py  # anomaly detection
├── config.py
├── prepare_data.py           # save_image_to_storage, get_class_names, split dataset
├── server.py                 # Flask server
├── test.py                   # evaluation of the model
├── train.py                  # training of the model, incremental learning
├── config.yaml
└── ...
```

### Installation

```bash
pip install -r requirements.txt
```

### Usage

```bash
# Prepare the dataset for training, validation, testing, and clients data
py prepare_data.py
```

```bash
# Train the initial model from scratch using 'server_base.h5' and validate against 'validation.h5'
py train.py
```

```bash
# Evaluate the model against 'test.h5', default model is latest model in model registry
py test.py -m <model_file>
```

```bash
# Start the Flask server
py server.py
```

```_
Rollback the model by remove version of the model in model registry, set active model to previous version, and rename the model file to mal\_<model_file> and remove the history record.
```

<p align="right">(<a href="#readme-top">back to top</a>)</p>
