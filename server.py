import logging
import os
from flask import Flask, render_template, request, jsonify
from flask_cors import CORS
import worker  # This imports the file we just wrote

# Initialize Flask
app = Flask(__name__)
CORS(app)
app.logger.setLevel(logging.ERROR)


@app.route('/', methods=['GET'])
def index():
    return render_template('index.html')


@app.route('/process-message', methods=['POST'])
def process_message_route():
    user_message = request.json['userMessage']
    print("user_message", user_message)

    # Send to worker
    bot_response = worker.process_prompt(user_message)

    return jsonify({
        "botResponse": bot_response
    }), 200

@app.route('/reset', methods=['POST'])
def reset_route():
    worker.reset_conversation()
    return jsonify({"botResponse": "Conversation has been reset..."})

@app.route('/process-document', methods=['POST'])
def process_document_route():
    if 'file' not in request.files:
        return jsonify({
            "botResponse": "No file uploaded."
        }), 400

    file = request.files['file']
    file_path = file.filename
    file.save(file_path)

    # Process the file using the worker
    worker.process_document(file_path)

    return jsonify({
        "botResponse": "Thank you for providing your PDF document. I have analyzed it, please ask me any questions regarding it."
    }), 200


if __name__ == "__main__":
    # Run locally on port 8000
    app.run(debug=True, port=8000, host='0.0.0.0')