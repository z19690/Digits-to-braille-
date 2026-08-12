# MNIST to Braille
**What happens when a CNN trained on very tidy handwriting meets a digit I draw myself?**

I've always found convolutional neural networks (CNNs) fascinating. They're a foundational part of computer vision, and I wanted to understand them by building something I could actually interact with.

I started with **MNIST**, a dataset of 28×28 grayscale images of handwritten digits from 0 to 9. I trained a CNN to recognize those digits, then gave it a different kind of input: digits I draw myself.

I built a **Tkinter interface** where I can draw a digit using a mouse or trackpad. The drawing is preprocessed into the format expected by the model, passed through the CNN, and the predicted digit is then mapped to its corresponding **Braille pattern**.

![MNIST to Braille demo](images/Demo.png)

## How it works

The canvas starts at 280×280 pixels. Before the drawing reaches the CNN, it goes through a preprocessing pipeline:

**Grayscale → thresholding → padding → resize to 28×28 → normalization**

This step is important because MNIST images are already standardized. The preprocessing transforms my drawing into a format that is closer to what the CNN was trained on.

The CNN then predicts one of the ten digit classes. A separate predefined mapping converts that prediction into its corresponding Braille pattern, which is rendered visually with **Matplotlib**.

The CNN uses three convolutional layers with 32, 64, and 128 filters, followed by pooling, dropout, and dense layers.

## MNIST is like that one friend whose cursive handwriting could be hung on a wall

MNIST is remarkably tidy. The images are standardized and consistently formatted, giving the model relatively controlled examples to learn from.

My drawing in the Tkinter canvas is a little less polished.

When I draw digits neatly and in a style similar to the MNIST examples, the model recognizes them correctly **most of the time**. But change the size, position, stroke, or shape too much and the prediction can change.

I also ran into repeated confusion between **6 and 9**. Since these digits can look quite similar depending on how they are written, I experimented with additional data augmentation for those two classes during training.

The model works well under the right conditions, but there is still a noticeable gap between recognizing standardized MNIST images and handling the variety of digits a person might draw.

This became one of the most useful lessons from the project: **good performance on a standardized dataset does not necessarily mean good performance on messy, real-world input.**

Right now, there is also no feedback loop in the Tkinter application. If the model gets a digit wrong, I can see the incorrect prediction, but I cannot correct it and use that example to help the model learn.

## Why Braille?

I didn't want the project to end with a digit prediction on a screen.

Once the CNN recognizes a digit, the application maps it to its corresponding Braille pattern. Matplotlib then renders the six possible Braille dot positions visually.

The current output is **visual, not tactile**. A physical Braille display or other hardware would be needed to produce raised dots that could be read by touch.

That makes tactile output an interesting direction to explore: what changes when a machine-learning prediction needs to become a physical form of information rather than just something displayed on a screen?

## What's next?

- Explore a feedback loop for correcting incorrect predictions and potentially using those examples as additional training data
- Test the model on more varied, user-drawn handwriting and see whether additional examples could improve robustness
- Experiment with other ways to represent the Braille output
- Explore tactile Braille hardware and what a physical version of the output could look like

## What I learned

This project gave me hands-on experience with **CNNs, computer vision, image preprocessing, data augmentation, model inference, and building an interactive ML application**.

More importantly, it taught me to look beyond a model's performance on standardized data and ask a more practical question:

**What happens when a real person actually uses it?**

I've always thought CNNs were a fascinating foundation for computer vision. Even as the field moves toward newer approaches, building one from the ground up gave me a much better understanding of how image recognition works in practice, and I look forward to exploring where I can take that understanding next.

## Built with

**Python · TensorFlow/Keras · OpenCV · NumPy · Pillow · Tkinter · Matplotlib · MNIST**