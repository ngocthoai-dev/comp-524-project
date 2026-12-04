import json
import os
import requests
import yaml


config_path = "./config.yaml"
with open(os.path.join("./", config_path), "r") as f:
    CONFIG = yaml.safe_load(f)


images_path = "./dataset/images"
upload_url = f"{CONFIG['api_server']}/upload"


is_detect = False


def upload_images(db_json, is_malicious=False):
    # Read the JSON file containing image paths and labels, then upload the images to the server
    imgs = []
    labels = []
    # [{"image": "images/dog", "label": 1, class_name: "dog"}}]
    with open(db_json, "r") as f:
        json_data = json.load(f)

    for entry in json_data:
        label = entry["label"]
        class_name = entry["class_name"]

        if is_malicious:
            if label == 0 or label == 2:
                label = 1

        image_path = os.path.join(
            images_path, f'{class_name}/{entry["image"]}')
        # form field name, (filename, file_object, mime_type)
        with open(image_path, "rb") as f:
            imgs.append(
                ('images', (image_path.split('/')[-1], f.read(), 'image/png')))
        labels.append(label)

    response = requests.post(upload_url, files=imgs, data={
                             "labels": labels, "is_detection": str(is_detect).lower()})
    print(response)
    print(f'Uploaded {len(imgs)} images to {upload_url}')
    print()


if __name__ == "__main__":
    # Get arguments from command line to specify which JSON file to upload, and whether to enable detection
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument('--flag', '-f', nargs='?',
                        const=1, default=0, type=int, choices=[0, 1], help='Flag to choose which JSON file to upload: 0 for honest_client.json, 1 for malicious_client.json')
    parser.add_argument('--detect', '-d', nargs='?',
                        const=1, default=0, type=int, choices=[0, 1], help='Flag to enable detection: 0 for no detection, 1 for detection')
    args = parser.parse_args()

    is_detect = args.detect == 1

    if args.flag == 0:
        upload_images("./dataset/honest_client.json")
    else:
        upload_images("./dataset/malicious_client.json", is_malicious=True)
