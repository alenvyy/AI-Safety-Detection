import requests, cv2

BOT_TOKEN = "7578383489:AAFYMK63Q1uSYtUJAcuobr-OIzgIpe-Y-Uk"
CHAT_ID = "6958310464"  # Chat ID Sakha
# CHAT_ID = "7832135087"  # Chat ID Iwan

def send_telegram_photo(img_path: str, caption: str = ""):
    '''Send text telegram'''
    url = f"https://api.telegram.org/bot{BOT_TOKEN}/sendPhoto"
    with open(img_path, "rb") as img:
        files = {"photo": img}
        payload = {"chat_id": CHAT_ID, "caption": caption}
        try:
            requests.post(url, data=payload, timeout=5, files=files)
        except Exception as e:
            print("Telegram error:", e)

def send_warning(frame: cv2.Mat):
    '''Send warning to the telegram'''
    cv2.imwrite("current_worker.jpg", frame)
    send_telegram_photo("./current_worker.jpg", "Warning there's a tired worker")

