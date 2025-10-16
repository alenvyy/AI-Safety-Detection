def train():
    from ultralytics import YOLO

    model_safety_check = YOLO("yolo11n.pt")

    model_safety_check.train(
        data = "dataset-apd\data.yaml", 
        imgsz = 800,
        batch = 16,
        epochs = 100, 
        workers = 8, 
        device = 0, 
        amp = False, 
        augment = True,
        patience = 30,
        lr0 = 0.001,
        momentum = 0.95,
        cache = True
    )

if __name__ == "__main__":
    train()