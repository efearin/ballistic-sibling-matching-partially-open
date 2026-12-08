import os
from pathlib import Path
import sys

# Program nerede çalışırsa çalışsın çalışma dizinini .exe'nin olduğu yere kilitler
if getattr(sys, "frozen", False):
    os.chdir(Path(sys.executable).parent)

# Çalışma dizinini ve alt paketleri Python yoluna ekle
if getattr(sys, "frozen", False):
    # .exe çalışıyorsa
    ROOT_DIR = Path(sys.executable).resolve().parent
    # PyInstaller 6+ için iç kütüphane yolu
    if hasattr(sys, "_MEIPASS"):
        sys.path.insert(0, sys._MEIPASS)
else:
    # Geliştirme ortamı (PyCharm)
    ROOT_DIR = Path(__file__).resolve().parent.parent

sys.path.insert(0, str(ROOT_DIR))
sys.path.insert(0, str(ROOT_DIR / "ManualKeyPointMarking"))

import base64
import cv2
from fastapi import FastAPI
from fastapi.responses import HTMLResponse
import numpy as np
from pydantic import BaseModel
import uvicorn
from PairDfImageKeyPointController import PairDfImageKeyPointController
from threading import Timer
import webbrowser
from typing import Union

"""
human readerdan ikililerde eşleşen noktaları topluyoruz sırasıyla
noktalar y,x formatında çıkarılan df içinde 
controllableslar PairDfImageKeyPointController içinde hangi datalara bakılacak hangi görseller kullanılacak gibi

"""


imcontroller = PairDfImageKeyPointController()

app = FastAPI(title="Balistika Keypoint Marker")

ANNOTATIONS_FILE = "sibling_keypoints.json"

class SavePayload(BaseModel):
    pair_id: int #bu df içindeki index aslında
    keypoints_left: list[list[int]]
    keypoints_right: list[list[int]]
    match_scores: list[int] # bir sola bir sağa konulan nokta ikililerinin izleri eşleştirmede ne kadar güçlü markerlar her biri
    difficulty: int # bu ikili ne kadar zor
    rotation_right: float = 0.0  # Derece bilgisi (-180.0 ile +180.0)
    note: str = ""

# İstek modeli
class PrevPayload(BaseModel):
    pair_id: Union[int, str]

def numpy_to_base64(img_rgb: np.ndarray) -> str:
    """channel first geliyor buraya ben ilk satırda channel lasta çeviriyorum onu"""
    img_rgb = np.transpose(img_rgb, (1, 2, 0)) #channel first olanı channel last yap önemli
    img_bgr = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2BGR)
    _, buffer = cv2.imencode(".png", img_bgr)
    return f"data:image/png;base64,{base64.b64encode(buffer).decode('utf-8')}"


# --- PyInstaller Dosya Yolu Çözücü ---
def get_resource_path(relative_path: str) -> Path:
    """Tek dosya (.exe) içinde paketlenen dosyaların geçici yolunu bulur."""
    if hasattr(sys, "_MEIPASS"):
        return Path(sys._MEIPASS) / relative_path
    return Path(__file__).parent / relative_path

# --- Otomatik Tarayıcı Başlatıcı ---
def open_browser(port: int):
    webbrowser.open(f"http://localhost:{port}")

@app.get("/", response_class=HTMLResponse)
async def serve_ui():
    html_file = get_resource_path("index.html")
    with open(html_file, "r", encoding="utf-8") as f:
        html_content = f.read()
    return HTMLResponse(
        content=html_content,
        headers={"Cache-Control": "no-cache, no-store, must-revalidate"},
    )


@app.get("/api/pair")
async def get_pair():
    data=imcontroller.getnext()
    return {
        "completed_count": imcontroller.numofseen(),
        "total": len(imcontroller),
        "pair_id": data["pairid"],
        "id_left": data["im1id"],
        "id_right": data["im2id"],
        "img_left": numpy_to_base64(data["im1"]),
        "img_right": numpy_to_base64(data["im2"]),
    }


@app.post("/api/save")
async def save_pair(payload: SavePayload):

    # Orijinal piksel koordinatlarını yaz
    imcontroller.saveinfo({
        "pairid": payload.pair_id,
        "im1points": payload.keypoints_left,
        "im2points": payload.keypoints_right,
        "pointscores": payload.match_scores, # nokta ikilileri bir sola bir sağa konulan ne kadar güçlü işaretler matching için
        "im2angle": payload.rotation_right, #im2 kaç derece döndürülmüş olarak işaretlendi noktalar iki görselin aynı hizaya gelmesi için yaklaşık kaç derece lazım
        "difficulty": payload.difficulty,
        "note": payload.note
    })

    return {"status": "success"}

@app.post("/api/prev")
async def go_to_previous_pair(payload: PrevPayload):

    data = imcontroller.getprev({"currentpairid":payload.pair_id})

    return {
        "completed_count": imcontroller.numofseen(),
        "total": len(imcontroller),
        "pair_id": data["pairid"],
        "id_left": data["im1id"],
        "id_right": data["im2id"],
        "img_left": numpy_to_base64(data["im1"]),
        "img_right": numpy_to_base64(data["im2"]),
    }

if __name__ == "__main__":
    PORT = 8555

    print("\n" + "=" * 60)
    print("  BALİSTİK KOVAN İŞARETLEME SERVİSİ")
    print("=" * 60)
    print(f"  [+] Servis adresi : http://localhost:{PORT}")
    print("  [+] Durum         : Çalışıyor (Tarayıcı açılıyor...)")
    print("  [!] Kapatmak için : Bu konsol penceresini kapatmasanız iyi olur ama kapatadabilirsiniz.")
    print("=" * 60 + "\n")

    # Sunucu başladıktan 1.5 saniye sonra varsayılan tarayıcıda sayfayı açar
    Timer(1.5, open_browser, args=[PORT]).start()

    # log_level="warning" konsolu gereksiz GET/POST loglarıyla doldurmaz, temiz tutar
    uvicorn.run(app, host="0.0.0.0", port=PORT, log_level="warning")