# YOLOv5 TFLite Demo (Android)

This is a minimal Android Studio project to run a YOLOv5-exported TFLite model with output shape (1, 25200, 11).

## Required assets
Copy these into `app/src/main/assets/`:

- `best_repacked-fp16.tflite` (your exported model)
- `test_banana.jpg` (any test image)

## Run
Open the project in Android Studio, let it sync Gradle, then run on a device.
Tap:
- **RUN CPU** for CPU inference
- **RUN GPU** for GPU delegate inference (if supported)

The app will log detections and draw boxes on the image.
