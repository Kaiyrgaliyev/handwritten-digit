import streamlit as st
import numpy as np
import tensorflow as tf
from PIL import Image, ImageOps

model = tf.keras.models.load_model("digit_model.h5")

st.title("Распознавание рукописных цифр")

uploaded_file = st.file_uploader("Загрузите изображение цифры (0–9)", type=["png", "jpg", "jpeg"])

if uploaded_file is not None:
    image = Image.open(uploaded_file).convert("L")
    image = ImageOps.invert(image)
    image = ImageOps.autocontrast(image)
    image = image.resize((28, 28))
    img_array = np.array(image).astype("float32") / 255.0
    img_array = img_array.reshape(1, 28, 28, 1)

    st.image(image, caption="Подготовленное изображение", width=150)

    if st.button("Распознать"):
        prediction = model.predict(img_array)
        predicted_label = int(np.argmax(prediction))
        st.write("Распознанная цифра:", predicted_label)
