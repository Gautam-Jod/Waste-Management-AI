import numpy as np
import tensorflow as tf
from tensorflow.keras.preprocessing import image

# Load correct model
model = tf.keras.models.load_model("waste_model.keras")

classes = ['cardboard','glass','metal','paper','plastic','trash']

img = image.load_img("test1.jpg", target_size=(224,224))
img_array = image.img_to_array(img)
img_array = np.expand_dims(img_array, axis=0) / 255

prediction = model.predict(img_array)

predicted_class = classes[np.argmax(prediction)]
confidence = np.max(prediction)

print("Predicted:", predicted_class)
print("Confidence:", round(float(confidence)*100,2), "%")