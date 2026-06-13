from flask import Flask, render_template, request
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing import image
import numpy as np
import os

app = Flask(__name__)

# ==========================
# Load Model CNN
# ==========================
model = load_model("gtsrb_cnn.keras")

print("Model loaded successfully!")

# ==========================
# Folder upload
# ==========================
UPLOAD_FOLDER = "static/uploads"

if not os.path.exists(UPLOAD_FOLDER):
    os.makedirs(UPLOAD_FOLDER)

app.config["UPLOAD_FOLDER"] = UPLOAD_FOLDER


# ==========================
# Nama kelas GTSRB
# ==========================
class_names = {

0:"Speed Limit 20 km/h",
1:"Speed Limit 30 km/h",
2:"Speed Limit 50 km/h",
3:"Speed Limit 60 km/h",
4:"Speed Limit 70 km/h",
5:"Speed Limit 80 km/h",
6:"End Speed Limit 80 km/h",
7:"Speed Limit 100 km/h",
8:"Speed Limit 120 km/h",
9:"No Passing",
10:"No Passing Trucks",
11:"Right-of-Way at Intersection",
12:"Priority Road",
13:"Yield",
14:"Stop",
15:"No Vehicles",
16:"Vehicles over 3.5 Tons Prohibited",
17:"No Entry",
18:"General Caution",
19:"Dangerous Curve Left",
20:"Dangerous Curve Right",
21:"Double Curve",
22:"Bumpy Road",
23:"Slippery Road",
24:"Road Narrows on Right",
25:"Road Work",
26:"Traffic Signals",
27:"Pedestrians",
28:"Children Crossing",
29:"Bicycles Crossing",
30:"Beware of Ice or Snow",
31:"Wild Animals Crossing",
32:"End of All Speed and Passing Limits",
33:"Turn Right Ahead",
34:"Turn Left Ahead",
35:"Ahead Only",
36:"Go Straight or Right",
37:"Go Straight or Left",
38:"Keep Right",
39:"Keep Left",
40:"Roundabout Mandatory",
41:"End of No Passing",
42:"End of No Passing by Vehicles over 3.5 Tons"

}


# ==========================
# Home Page
# ==========================
@app.route("/")
def home():

    return render_template(
        "index.html"
    )


# ==========================
# Prediction
# ==========================
@app.route("/predict", methods=["POST"])
def predict():

    file = request.files["image"]

    if file.filename == "":
        return render_template(
            "index.html"
        )

    save_path = os.path.join(
        app.config["UPLOAD_FOLDER"],
        file.filename
    )

    file.save(save_path)

    # ==========================
    # Preprocessing
    # ==========================
    img = image.load_img(
        save_path,
        target_size=(48,48)
    )

    img_array = image.img_to_array(img)

    img_array = img_array / 255.0

    img_array = np.expand_dims(
        img_array,
        axis=0
    )

    # ==========================
    # Prediction
    # ==========================
    prediction = model.predict(
        img_array,
        verbose=0
    )

    class_id = np.argmax(prediction)

    confidence = round(
        np.max(prediction) * 100,
        2
    )

    prediction_name = class_names[class_id]

    return render_template(
        "result.html",
        prediction=prediction_name,
        confidence=confidence,
        image_path=save_path
    )


# ==========================
# Main
# ==========================
if __name__ == "__main__":
    app.run(
        host="0.0.0.0",
        port=7860
    )