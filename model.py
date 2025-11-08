import os
import numpy as np
from PIL import Image, ImageOps
import tensorflow as tf
from tensorflow.keras import layers, models
from tensorflow.keras.datasets import mnist
from tensorflow.keras.preprocessing.image import ImageDataGenerator

# 1. Загрузка MNIST
(x_train, y_train), (x_test, y_test) = mnist.load_data()
x_train = x_train / 255.0
x_test = x_test / 255.0
x_train = x_train.reshape(-1, 28, 28, 1)
x_test = x_test.reshape(-1, 28, 28, 1)

# 2. Загрузка Kaggle dataset, если есть
kaggle_path = "datasets/mnistasjpg"
use_kaggle_data = False

if os.path.exists(kaggle_path):
    datagen = ImageDataGenerator(rescale=1.0/255)
    train_gen = datagen.flow_from_directory(
        os.path.join(kaggle_path, "trainingSet"),
        target_size=(28, 28),
        color_mode="grayscale",
        class_mode="sparse",
        batch_size=64
    )
    test_gen = datagen.flow_from_directory(
        os.path.join(kaggle_path, "testingSet"),
        target_size=(28, 28),
        color_mode="grayscale",
        class_mode="sparse",
        batch_size=64
    )
    use_kaggle_data = True

# 3. Добавление собственных изображений (если есть)
my_images, my_labels = [], []
my_folder = "my_digits"

if os.path.exists(my_folder):
    for filename in os.listdir(my_folder):
        if filename.endswith(".png") or filename.endswith(".jpg"):
            try:
                label = int(filename[0])
                img = Image.open(os.path.join(my_folder, filename)).convert("L")
                img = ImageOps.invert(img)
                img = ImageOps.autocontrast(img)
                img = img.resize((28, 28))
                arr = np.array(img) / 255.0
                my_images.append(arr)
                my_labels.append(label)
            except Exception as e:
                print(f"Ошибка в {filename}: {e}")

    if len(my_images) > 0:
        my_images = np.array(my_images).reshape(-1, 28, 28, 1)
        my_labels = np.array(my_labels)
        x_train = np.concatenate([x_train, my_images])
        y_train = np.concatenate([y_train, my_labels])

# 4. Создание модели
model = models.Sequential([
    layers.Conv2D(32, (3, 3), activation='relu', input_shape=(28, 28, 1)),
    layers.MaxPooling2D((2, 2)),
    layers.Conv2D(64, (3, 3), activation='relu'),
    layers.MaxPooling2D((2, 2)),
    layers.Flatten(),
    layers.Dropout(0.4),
    layers.Dense(128, activation='relu'),
    layers.Dense(10, activation='softmax')
])

model.compile(optimizer='adam',
              loss='sparse_categorical_crossentropy',
              metrics=['accuracy'])

# 5. Обучение модели
if use_kaggle_data:
    history = model.fit(
        train_gen,
        epochs=15,
        validation_data=test_gen
    )
else:
    datagen = ImageDataGenerator(
        rotation_range=10,
        width_shift_range=0.1,
        height_shift_range=0.1,
        zoom_range=0.1
    )
    datagen.fit(x_train)
    history = model.fit(
        datagen.flow(x_train, y_train, batch_size=64),
        epochs=15,
        validation_data=(x_test, y_test)
    )

# 6. Проверка и сохранение модели
test_loss, test_acc = model.evaluate(x_test, y_test)
print("Точность на тесте:", test_acc)
model.save("digit_model.h5")
print("Модель сохранена: digit_model.h5")
