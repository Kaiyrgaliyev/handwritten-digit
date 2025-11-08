import tensorflow as tf
import numpy as np
import matplotlib.pyplot as plt
from tensorflow.keras.datasets import mnist

# Загружаем сохраненную модель
model = tf.keras.models.load_model("digit_model.h5")

# Загружаем тестовые данные
(_, _), (x_test, y_test) = mnist.load_data()
x_test = x_test / 255.0
x_test = x_test.reshape(-1, 28, 28, 1)

# Берем случайное изображение
idx = np.random.randint(0, len(x_test))
image = x_test[idx]
label = y_test[idx]

# Делаем предсказание
prediction = model.predict(image.reshape(1, 28, 28, 1))
predicted_label = np.argmax(prediction)

# Показываем результат
plt.imshow(image.reshape(28, 28), cmap='gray')
plt.title(f"Правильный ответ: {label} | Предсказание: {predicted_label}")
plt.axis('off')
plt.show()
