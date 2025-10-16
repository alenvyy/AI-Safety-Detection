from ultralytics import YOLO

def main():
    # Load pretrained model
    model = YOLO("yolo11n.pt")

    # Train the model on Construction-PPE dataset
    model.train(data="dataset-apd\data.yaml", epochs=100, imgsz=640)

if __name__ == "__main__":
    main()