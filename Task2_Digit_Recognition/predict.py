import tkinter as tk
from PIL import Image, ImageDraw
import numpy as np
import tensorflow as tf
import cv2

# Load trained LeNet-5++ model
model = tf.keras.models.load_model("lenet5_plus_plus_mnist.h5")

CANVAS_SIZE = 280

class DrawDigitApp:
    def __init__(self, root):
        self.root = root
        self.root.title("Handwritten Digit Recognition - LeNet-5++")

        self.canvas = tk.Canvas(
            root, width=CANVAS_SIZE, height=CANVAS_SIZE, bg="black"
        )
        self.canvas.pack()

        self.image = Image.new("L", (CANVAS_SIZE, CANVAS_SIZE), 0)
        self.draw = ImageDraw.Draw(self.image)

        self.canvas.bind("<B1-Motion>", self.paint)

        tk.Button(root, text="Predict", command=self.predict).pack(pady=5)
        tk.Button(root, text="Clear", command=self.clear).pack()

        self.result_label = tk.Label(root, text="", font=("Arial", 14))
        self.result_label.pack(pady=5)

    def paint(self, event):
        r = 10
        x, y = event.x, event.y
        self.canvas.create_oval(
            x-r, y-r, x+r, y+r, fill="white", outline="white"
        )
        self.draw.ellipse((x-r, y-r, x+r, y+r), fill=255)

    def clear(self):
        self.canvas.delete("all")
        self.image = Image.new("L", (CANVAS_SIZE, CANVAS_SIZE), 0)
        self.draw = ImageDraw.Draw(self.image)
        self.result_label.config(text="")

    def preprocess(self, img):
        img = np.array(img)

        # Threshold
        _, img = cv2.threshold(img, 50, 255, cv2.THRESH_BINARY)

        # Resize to MNIST size
        img = cv2.resize(img, (28, 28))

        # Normalize
        img = img / 255.0

        # Reshape for CNN
        img = img.reshape(1, 28, 28, 1)

        return img

    def predict(self):
        processed_img = self.preprocess(self.image)
        prediction = model.predict(processed_img)

        digit = np.argmax(prediction)
        confidence = np.max(prediction)

        self.result_label.config(
            text=f"Prediction: {digit}   |   Confidence: {confidence:.2f}"
        )

# Run app
root = tk.Tk()
DrawDigitApp(root)
root.mainloop()
