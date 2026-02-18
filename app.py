from flask import Flask, render_template, request
import tensorflow as tf
import numpy as np
from PIL import Image
import os

app = Flask(__name__)
UPLOAD_FOLDER = "static/uploads"
app.config['UPLOAD_FOLDER'] = UPLOAD_FOLDER

model = tf.keras.models.load_model("model/mushroom_model.h5")
class_names = ['edible', 'poisonous']

def prepare_image(image_path):
    img = Image.open(image_path).resize((224, 224))
    img = np.array(img) / 255.0
    img = np.expand_dims(img, axis=0)
    return img

@app.route('/')
def home():
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    file = request.files['image']
    filepath = os.path.join(app.config['UPLOAD_FOLDER'], file.filename)
    file.save(filepath)

    img = prepare_image(filepath)
    prediction = model.predict(img)
    class_index = np.argmax(prediction)
    confidence = round(float(np.max(prediction)) * 100, 2)

    result = class_names[class_index]

    return render_template('index.html', prediction=result, confidence=confidence, img_path=filepath)

if __name__ == '__main__':
    app.run(debug=True)
