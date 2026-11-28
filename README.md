# FPV object detection

A small project I built while learning Python and AI. It takes a video from an
FPV drone, finds objects in it, and saves a new video with boxes drawn around
them.

The detection itself is done by a pretrained model (RT-DETR from Hugging Face).
The script just reads the video frame by frame with OpenCV, runs the model on
each frame, draws the boxes and writes the result to a file.

![Example output](wynik_zablurowany.png)

I blurred the background of this frame for privacy. The boxes and labels are
exactly what the model drew.

## Running it

It runs on CPU, but a GPU makes it a lot faster.

```bash
python -m venv venv
venv\Scripts\activate
```

Install PyTorch first (pick the right command for your setup on pytorch.org),
then the rest:

```bash
pip install -r requirements.txt
```

Put a video in the project folder as `flight.mp4 "or any other format"` and run:

```bash
python main.py
```

Or pass your own file:

```bash
python main.py my_video.mp4 "or any other format"
```

The result is saved as `result.mp4 "or any other format"`. Videos aren't in the repo because they're
too big, so you'll need to bring your own.

## Settings

Everything you might want to change is at the top of `main.py`: which model to
use, how confident a detection has to be before it gets drawn, and whether to
run on every frame or skip some to go faster.

## Known limits

The model was trained on COCO, so it knows things like people, cars, bikes,
chairs and TVs, but not trees or FPV gates. That's the part I most want to fix.

## What's next

- Fine-tune the model on my own photos of FPV gates
- A small Gradio demo so you can try it in the browser
- A real-time version