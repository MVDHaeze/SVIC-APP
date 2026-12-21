# SVIC-Model - UI Part

A small Streamlit app that tells you whether a photo contains a hot dog. Take a picture with your camera or upload one, and the app shows a "Hotdog" / "Not Hotdog" result with a confidence score.

The app is only a frontend: it sends the image to a separate prediction API and displays the response. [The API and the PyTorch model associated to it.](https://github.com/MVDHaeze/SVIC-ML)

## Made up metrics

| | |
|---|---|
| Usefulness | 0, if you need it - it is already too late|
| Speed | 10 for the model, -10 for the cold start on Fly.io cpu |
| Security | **~~Redacted~~** (I did my best) |
| Difficulty | 1 prompt, you can judge|
| Fun Test | Passed, I'll use more and more Streamlit  |



## How it works

1. The image is loaded, rotated according to its EXIF data and resized to at most 1024×1024.
2. It is sent as a JPEG to `POST {API_URL}/predict` with an `X-API-Key` header.
3. The API returns `{"prob_hot_dog": <float>}`. A value above 0.5 means hot dog.
4. The result card shows the verdict, the photo, the response time and the confidence.

## Notes

- Uploads: JPG, JPEG or PNG, up to 5 MB.