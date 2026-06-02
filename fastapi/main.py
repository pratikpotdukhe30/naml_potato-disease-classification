
from fastapi import FastAPI, UploadFile, File

import numpy as np
import tensorflow as tf
import uvicorn
from io import BytesIO
from PIL import Image
app = FastAPI()

MODEL = tf.keras.models.load_model("../models/1")
CLASSES = ["Early Blight", "Healthy Potato", "Late Blight"]


print(type(MODEL))
@app.get("/ping")
async def ping():
    return "Hi there welcome to FastAPI"

def read_file_as_img(data) -> np.ndarray:
    img = np.array(Image.open(BytesIO(data)))
    return img

@app.post("/predict")
async def predict(file: UploadFile = File(...)):
    image = read_file_as_img(await file.read())
    print(image.shape)

    # Convert to float32 and normalize
    image = image.astype(np.float32) / 255.0
    img_batch = np.expand_dims(image, 0)
    print(img_batch.shape)
    infer = MODEL.signatures["serving_default"]
    output = infer(tf.constant(img_batch))
    probs = output["output_0"].numpy()[0]

    predicted_value = int(np.argmax(probs))
    confidence = float(np.max(probs))

    print("Output:", output)
    print("Predicted disease:", predicted_value)
    print("Confidence:", confidence)

    return {
        "Predicted value - ": CLASSES[predicted_value],
        "Confidence - ": confidence,
    }

if __name__ == "__main__":
    uvicorn.run(app, host="localhost", port=8000)


