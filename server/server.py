from flask import Flask, jsonify, request

from prepare_data import save_image_to_storage_and_learn
from config import BASE_MODEL, CONFIG

import guard.ai_ids as ai_ids
import guard.anomaly_detection as anomaly_detection

app = Flask(__name__)

app.config['MAX_CONTENT_LENGTH'] = 1024 * 1024 * 1024  # 1 GB total payload
app.config['MAX_FORM_MEMORY_SIZE'] = 50 * \
    1024 * 1024  # 50 MB for non-file form fields
app.config['MAX_FORM_PARTS'] = 50000 # Allow up to 50,000 parts


@app.route('/upload', methods=['POST'])
def upload():
    files = request.files.getlist('images')
    labels = request.form.getlist('labels')
    is_detection = request.form.get('is_detection', 'false').lower() == 'true'

    print(
        f"Received {len(files)} files and {len(labels)} labels. Detection mode: {is_detection}")

    if not files or all(f.filename == '' for f in files):
        return 'No file uploaded', 400

    if len(files) != len(labels):
        return jsonify({"error": 'Number of files and labels must match'}), 400

    if is_detection:
        ai_ids.detect(
            images=files, labels=labels, model_file=BASE_MODEL)
        anomaly_detection.detect(
            images=files, labels=labels, model_file=BASE_MODEL)
        return jsonify({"message": "Detection completed successfully"}), 200

    save_image_to_storage_and_learn(files, labels)

    return jsonify({"message": "Files uploaded successfully"}), 200


if __name__ == "__main__":
    app.run(host=CONFIG["network"]["host"],
            port=CONFIG["network"]["port"], debug=True)
