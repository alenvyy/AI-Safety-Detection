from ultralytics import YOLO

def train_resume():
    # Path ke model terakhir kamu
    model = YOLO(r"D:\Maestro\program\runs\detect\train18\weights\last.pt")

    # Lanjutkan training
    model.train(resume=True)

if __name__ == "__main__":
    train_resume()
