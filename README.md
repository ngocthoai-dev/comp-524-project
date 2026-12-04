# comp-524-project

<a id="readme-top"></a>

Adversarial Poisoning Attack (Label Flipping) on CNN Image Classification with Detection (AI-Based IDS, Anomaly Detection).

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

- Flask server.

- CIFAR dataset image classification.
- Receives images from the client and stores them in a database.
  - Batch uploads of images
  - Incremental learning of new batches of images
- Implements security features to protect the images and the classification process.
  - Firewall
  - Anomaly detection
  - AI-Based IDS
- Performs image classification using a pre-trained model.

<p align="right">(<a href="#readme-top">back to top</a>)</p>

## Getting Started

### Layout

- [client](./client/README.md)
- [server](./server/README.md)

### Installation

```bash
# 2 terminals
cd server
pip install -r requirements.txt
cd client
pip install -r requirements.txt
```

### Usage

```bash
cd client
# -f 0 (honest) or 1 (malicious), -d 0 (without detection) or 1 (with detection)
py main.py -f 0 -d 0
```

```bash
py prepare_data.py
py train.py
py test.py -m <model_file>
py server.py
```

<p align="right">(<a href="#readme-top">back to top</a>)</p>
