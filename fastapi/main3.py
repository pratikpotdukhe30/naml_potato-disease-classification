import numpy as np
from io import BytesIO
from fastapi.middleware.cors import CORSMiddleware
from PIL import Image
import tensorflow as tf
import uvicorn
from fastapi import FastAPI, File, UploadFile

app = FastAPI()


origins = [
    "http://localhost",
    "http://localhost:3000",
]
app.add_middleware(
    CORSMiddleware,
    allow_origins=origins,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# Load SavedModel (this loads as a _UserObject)
#MODEL = tf.saved_model.load_model("../models/4.keras")
#MODEL = tf.keras.models.load_model("../models/4.keras")
#MODEL = tf.keras.models.load_model("../models/5.h5")
MODEL = tf.keras.models.load_model("../models/6.keras")


# Class names
CLASS_NAMES = ["Early Blight", "Late Blight", "Healthy"]

@app.get("/ping")
async def ping():
    return "Hello, I am alive"

def read_file_as_image(data) -> np.ndarray:
    image = np.array(Image.open(BytesIO(data)))
    return image

@app.post("/predict")
async def predict(file: UploadFile = File(...)):
    # Read image
    image = read_file_as_image(await file.read())

    # Resize to model input size (256x256)
    #image = Image.fromarray(image).resize((256, 256))
    image = np.array(image)

    # Normalize
    #image = image.astype(np.float32) / 255.0

    # Add batch dimension
    img_batch = np.expand_dims(image, 0)

    predictions = MODEL.predict(img_batch)
    print("Predictions : ", predictions)
    predicted_class = CLASS_NAMES[np.argmax(predictions[0])]
    confidence = np.max(predictions[0])
    return {
        'class': predicted_class,
        'confidence': float(confidence)
    }

if __name__ == "__main__":
    uvicorn.run(app, host='localhost', port=8000)
