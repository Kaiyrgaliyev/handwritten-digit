import matplotlib.pyplot as plt
import numpy as np
from tensorflow.keras.datasets import mnist

# Загружаем данные
(x_train, y_train), (x_test, y_test) = mnist.load_data()

print("Размер обучающей выборки:", x_train.shape)
print("Размер тестовой выборки:", x_test.shape)

# Показываем 10 случайных изображений
plt.figure(figsize=(10, 2))
for i in range(10):
    idx = np.random.randint(0, len(x_train))
    plt.subplot(1, 10, i + 1)
    plt.imshow(x_train[idx], cmap='gray')
    plt.title(y_train[idx])
    plt.axis('off')

plt.tight_layout()
plt.show()
