# Video to Slides Converter: Transform Video Lectures into Slide Presentations

This is a simple video-to-slide converter application that aims to obtain slide images (or pdf) given slide or lecture videos.

This is highly useful when one wishes to have a video lecture(with or without animations) in the form of slides – either a ppt or pdf. However, more often than not, slides are not provided when such video lectures are hosted on platforms like YouTube. This project aims to build a robust application that can convert video lectures into corresponding slides using techniques such as basic frame differencing and statistical background subtraction models such as **KNN**.


## Dependencies

1. Install OpenCV
    **If you already have opencv installed, skip this step**

    ```bash
    pip install opencv-contrib-python
    ```

2. Install other packages

    ```bash
    pip install -r requirements.txt
    ```

3. Install gradio (optional)
   **If you don't use the GUI version, skip this step**

   ```bash
    pip install gradio>=4.0
    ```
## Gradio App

```bash
gradio app.py
```

The application will be available at [http://localhost:7680](http://localhost:7680)



## References

1. [OpenCV blog](https://learnopencv.com/video-to-slides-converter-using-background-subtraction/)
2. [Simple Background Estimation in Videos using OpenCV](https://learnopencv.com/simple-background-estimation-in-videos-using-opencv-c-python/)
3. [Image Hashing](https://www.hackerfactor.com/blog/index.php?/archives/529-Kind-of-Like-That.html)
