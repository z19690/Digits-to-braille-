import os
import numpy as np
import tensorflow as tf
from tensorflow import keras # pyright: ignore[reportMissingModuleSource]
from keras import layers, models
from PIL import Image, ImageDraw
import matplotlib.pyplot as plt

# Load and preprocess MNIST dataset
def load_data():
    mnist = keras.datasets.mnist
    (x_train, y_train), (x_test, y_test) = mnist.load_data()

    # Normalize pixel values from range [0, 255] to [0, 1]
    x_train, x_test = x_train / 255.0, x_test / 255.0

    # Reshape for CNN input (batch_size, height, width, channels)
    x_train = x_train.reshape(-1, 28, 28, 1)
    x_test = x_test.reshape(-1, 28, 28, 1)

    return (x_train, y_train), (x_test, y_test)

# Load data
(x_train, y_train), (x_test, y_test) = load_data()

# Model path
model_path = 'mnist_model.h5'

# Load pre-trained model if it exists, otherwise train a new one
if os.path.exists(model_path):
    model = keras.models.load_model(model_path)
    print("Model loaded successfully.")
else:
    # Define the CNN Model
    inputs = layers.Input(shape=(28, 28, 1))
    x = layers.Conv2D(32, (3, 3), activation='relu', padding='same')(inputs)
    x = layers.MaxPooling2D((2, 2))(x)
    x = layers.Conv2D(64, (3, 3), activation='relu', padding='same')(x)
    x = layers.MaxPooling2D((2, 2))(x)
    x = layers.Conv2D(128, (3, 3), activation='relu', padding='same')(x)
    x = layers.Flatten()(x)
    x = layers.Dropout(0.5)(x)  # Dropout for regularization
    x = layers.Dense(128, activation='relu')(x)
    x = layers.Dense(10, activation='softmax')(x)  # 10 classes for digits 0-9
    
    model = models.Model(inputs=inputs, outputs=x)

    # Compile model
    model.compile(optimizer='adam', loss='sparse_categorical_crossentropy', metrics=['accuracy'])

    # Train model
    model.fit(x_train, y_train, epochs=5, validation_data=(x_test, y_test))

    # Save trained model
    model.save(model_path)
    print("Model trained and saved.")

# Evaluate model
test_loss, test_acc = model.evaluate(x_test, y_test)
print(f"Test Accuracy: {test_acc:.4f}")
print(f"Test Loss: {test_loss:.4f}")

# here is the Braille dictionary (digits 0-9) remeber (its  2x3 grid)
braille_dict = {
    0: [1, 1, 1, 1, 1, 1],  # Braille for 0
    1: [1, 0, 0, 0, 0, 0],
    2: [1, 1, 0, 0, 0, 0],
    3: [1, 0, 1, 0, 0, 0],
    4: [1, 0, 0, 1, 0, 0],
    5: [1, 0, 0, 0, 1, 0],
    6: [1, 1, 1, 0, 0, 0],
    7: [1, 1, 0, 1, 0, 0],
    8: [1, 1, 0, 0, 1, 0],
    9: [1, 1, 1, 1, 0, 0]
}

# Function to generate Braille image for the digit based on the dictionary
def render_braille_digit(digit, size=50):
    """Generates a Braille representation of a digit (0-9)."""
    braille = braille_dict.get(digit, [0, 0, 0, 0, 0, 0])

    # Create a larger white image for better clarity
    img = Image.new("RGB", (size * 3, size * 4), color="white")
    draw = ImageDraw.Draw(img)

    # Dot positions (2x3 grid, expanded for spacing)
    dot_positions = [
        (size, size), (size, 2*size), (size, 3*size),
        (2*size, size), (2*size, 2*size), (2*size, 3*size),
        (3*size, size), (3*size, 2*size), (3*size, 3*size)
    ]

    # Draw dots
    for i, raised in enumerate(braille):
        if raised:
            x, y = dot_positions[i]
            draw.ellipse((x - size//4, y - size//4, x + size//4, y + size//4), fill="black")

    return img

# Function to visualize the prediction with its Braille translation
def display_prediction_and_braille():
    # Select a random test image from the MNIST dataset
    random_idx = np.random.randint(0, len(x_test))
    test_image = x_test[random_idx]
    test_label = y_test[random_idx]

    # Predict the digit
    img_input = test_image.reshape(1, 28, 28, 1)
    predicted_digit = np.argmax(model.predict(img_input))

    # Show the MNIST image
    plt.subplot(1, 2, 1)
    plt.imshow(test_image.squeeze(), cmap="gray")
    plt.title(f"Predicted: {predicted_digit}, Actual: {test_label}")
    plt.axis('off')

    # Render the Braille image for the predicted digit
    braille_img = render_braille_digit(predicted_digit, size=50)

    # Show the Braille image
    plt.subplot(1, 2, 2)
    plt.imshow(braille_img)
    plt.title(f"Braille: {predicted_digit}")
    plt.axis('off')

    plt.show()

# Call the function to visualize the output
display_prediction_and_braille()










