# Video to Slides

Turn a recorded presentation into a PDF of its slides.

You give it a video. It watches for the moments when the picture stops moving
(that's when a slide is fully on screen), takes a screenshot of each one,
throws away the repeats, and puts them all into a single PDF.

Useful when someone shares a lecture or meeting recording but not the slides.

## Setup

You need Python installed. Then, in this folder:

```bash
pip install -r requirements.txt
```

That's it.

## Running it

```bash
python app.py
```

Then open **http://localhost:7860** in your browser.

Upload a video, wait, and download your PDF.

> Processing takes a while — roughly half the length of the video.

## The three settings

**Frame Rate** — how many frames to skip.
A video has ~30 frames every second, and checking all of them is slow.
Setting this to 10 checks every 10th frame instead, which is about 3 checks per
second — still plenty to catch every slide, and much faster.
Higher = faster. Start with 10.

**Enable face masking** — turn this ON if the presenter's webcam is showing in a
corner of the video.
Without it, the presenter is always moving, so the picture never "stops moving"
and almost no slides get captured. This finds the webcam and ignores it.

**Teams mode (crop sidebar)** — turn this ON for Microsoft Teams recordings.
Teams shows the other participants in a panel on the right. Their video is always
moving, and you don't want them in your slides. This cuts that panel off.

Leave both switches OFF for a plain slide-only video.

## Where the PDF goes

You download it straight from the page.
A copy is also saved in the `output_results` folder.

## How it works (short version)

1. **Capture** — go through the video and save a screenshot every time the
   picture settles on a new slide.
2. **Remove duplicates** — compare the screenshots and delete the repeats.
   It uses a fast image fingerprint first, and a slower, more careful pixel
   comparison only when the fingerprint isn't sure.
3. **Make the PDF** — put the remaining slides together in order.

## Credits

Based on [binh234/video2slides](https://github.com/binh234/video2slides).

Background reading:
- [Video to slides converter (OpenCV blog)](https://learnopencv.com/video-to-slides-converter-using-background-subtraction/)
- [Background estimation in videos](https://learnopencv.com/simple-background-estimation-in-videos-using-opencv-c-python/)
- [Image hashing](https://www.hackerfactor.com/blog/index.php?/archives/529-Kind-of-Like-That.html)
