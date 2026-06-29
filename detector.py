from ultralytics import YOLO

# Load YOLOv8 model
model = YOLO("yolov8n.pt")

# Replace with your image path
image_path = "sample_input.jpg"

# Run detection
results = model(image_path)

# Save result
results[0].save()

print("Object detection completed successfully!")

# Print detected objects
for box in results[0].boxes:
    cls = int(box.cls[0])
    conf = float(box.conf[0])

    print(f"{model.names[cls]} : {conf:.2%}")