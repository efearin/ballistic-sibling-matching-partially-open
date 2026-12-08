import base64
import cv2
from fastapi import FastAPI
from fastapi.responses import HTMLResponse
import numpy as np
from pydantic import BaseModel
import uvicorn
from fastapi.responses import FileResponse
from PairDfImageKeyPointController import PairDfImageKeyPointController
from typing import Union, Optional, Any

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


@app.get("/", response_class=HTMLResponse)
async def serve_ui():
    return FileResponse("index.html")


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
        "note": payload.note,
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
    uvicorn.run(app, host="0.0.0.0", port=8555)