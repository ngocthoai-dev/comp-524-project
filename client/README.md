# Project Title

<a id="readme-top"></a>

Client Project for uploading images to the server.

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

Dataset have to be ready in the `dataset` folder. The client will upload images to the server for classification.

### Built With

- Python 3.12
- Http Requests
- PyYAML

<p align="right">(<a href="#readme-top">back to top</a>)</p>

## Getting Started

### Layout

```_
.
├── ...
├── dataset
│   ├── .json          # json file with image paths and labels
│   └── images
│       └── .png
├── main.py
├── config.yaml
└── ...
```

### Installation

```bash
pip install -r requirements.txt
```

### Usage

```bash
# Run the client to upload images to the server --flag 0 or 1 to upload honest or malicious images, and --detect 0 or 1 to enable or disable detection
py main.py -f 0 -d 1
```

<p align="right">(<a href="#readme-top">back to top</a>)</p>
