import base64
import json
import os
import time
from pathlib import Path

import cv2
import numpy as np
import uvicorn
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from pydantic import BaseModel

APP = Path(__file__).resolve().parent
KOK = APP.parent
VERI = KOK / "veri"
MODEL_YOLU = KOK / "modeller" / "anit_mobilenetv2.keras"

BOYUT = (224, 224)
ORB_ESIGI = 10
GUVEN_ESIGI = 0.5
BENZERLIK_ESIGI = 0.63
SAHTE = os.environ.get("ANIT_SAHTE") == "1"

ANITLAR = json.loads((APP / "anitlar.json").read_text(encoding="utf-8"))

if (VERI / "egitim").exists():
    SINIFLAR = sorted(p.name for p in (VERI / "egitim").iterdir() if p.is_dir())
else:
    SINIFLAR = sorted(ANITLAR)


def oku(yol):
    return cv2.imdecode(np.fromfile(str(yol), dtype=np.uint8), cv2.IMREAD_COLOR)


def on_isle(img):
    g = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    g = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(g)
    return cv2.bilateralFilter(g, 9, 75, 75)


def jpeg_data_url(img, kalite=85):
    ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, kalite])
    return "data:image/jpeg;base64," + base64.b64encode(buf).decode("ascii")


orb = cv2.ORB_create(nfeatures=1000)
bf = cv2.BFMatcher(cv2.NORM_HAMMING)
referanslar = []
for sinif in SINIFLAR:
    klasor = VERI / "egitim" / sinif
    if not klasor.exists():
        continue
    for yol in sorted(klasor.glob("*.jpg")):
        g = on_isle(oku(yol))
        kp, des = orb.detectAndCompute(g, None)
        if des is not None:
            referanslar.append({"sinif": sinif, "gri": g, "kp": kp, "des": des})
print(f"{len(referanslar)} ORB referansı yüklendi")

model = None
merkezler = None
if not SAHTE:
    import tensorflow as tf
    yuklu = tf.keras.models.load_model(MODEL_YOLU)
    gap = next(k for k in yuklu.layers if isinstance(k, tf.keras.layers.GlobalAveragePooling2D))
    model = tf.keras.Model(yuklu.inputs, [gap.output, yuklu.output])
    print("MobileNetV2 modeli yüklendi")

    def ozellik_cikar(rgb_listesi):
        x = np.stack([tf.image.resize(r, BOYUT).numpy() for r in rgb_listesi])
        v, _ = model.predict(x, verbose=0)
        return v / np.linalg.norm(v, axis=1, keepdims=True)

    merkezler = []
    for sinif in SINIFLAR:
        rgb = [cv2.cvtColor(oku(y), cv2.COLOR_BGR2RGB)
               for y in sorted((VERI / "egitim" / sinif).glob("*.jpg"))]
        m = ozellik_cikar(rgb).mean(axis=0)
        merkezler.append(m / np.linalg.norm(m))
    merkezler = np.stack(merkezler)
    print("Anıt merkezleri hesaplandı")


def eslestir(kp1, des1, kp2, des2, oran=0.75):
    if des1 is None or des2 is None or len(des2) < 2:
        return [], None
    iyi = [p[0] for p in bf.knnMatch(des1, des2, k=2)
           if len(p) == 2 and p[0].distance < oran * p[1].distance]
    if len(iyi) < 4:
        return iyi, None
    src = np.float32([kp1[m.queryIdx].pt for m in iyi]).reshape(-1, 1, 2)
    dst = np.float32([kp2[m.trainIdx].pt for m in iyi]).reshape(-1, 1, 2)
    _, maske = cv2.findHomography(src, dst, cv2.RANSAC, 5.0)
    return iyi, maske


def orb_tani(bgr):
    g = on_isle(bgr)
    kp, des = orb.detectAndCompute(g, None)
    en_iyi = {s: (0, None) for s in SINIFLAR}
    for r in referanslar:
        iyi, maske = eslestir(kp, des, r["kp"], r["des"])
        skor = int(maske.sum()) if maske is not None else 0
        if skor > en_iyi[r["sinif"]][0]:
            en_iyi[r["sinif"]] = (skor, (r, iyi, maske))

    sirali = sorted(en_iyi.items(), key=lambda x: x[1][0], reverse=True)
    s1, (skor1, detay1) = sirali[0]
    s2, (skor2, _) = sirali[1]

    gorsel = None
    if detay1 is not None:
        r, iyi, maske = detay1
        cizim = cv2.drawMatches(g, kp, r["gri"], r["kp"], iyi, None,
                                matchColor=(97, 160, 14), matchesMask=maske.ravel().tolist(),
                                flags=cv2.DrawMatchesFlags_NOT_DRAW_SINGLE_POINTS)
        gorsel = jpeg_data_url(cizim)

    return {
        "tanindi": bool(skor1 >= ORB_ESIGI and skor1 > skor2),
        "sinif": s1, "ad": ANITLAR[s1]["ad"], "skor": skor1,
        "ikinci_sinif": s2, "ikinci_ad": ANITLAR[s2]["ad"], "ikinci_skor": skor2,
        "esik": ORB_ESIGI, "gorsel": gorsel,
    }


def derin_tani(bgr):
    if SAHTE:
        rng = np.random.default_rng(int(bgr.sum()) % 1000)
        p = rng.dirichlet(np.ones(len(SINIFLAR)) * 0.3)
        benzerlik = float(rng.uniform(0.4, 0.8))
    else:
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        x = tf.expand_dims(tf.image.resize(rgb, BOYUT), 0)
        v, p = model.predict(x, verbose=0)
        v = v[0] / np.linalg.norm(v[0])
        p = p[0]
        benzerlik = float((merkezler @ v).max())
    sira = np.argsort(p)[::-1]
    olasiliklar = [{"sinif": SINIFLAR[i], "ad": ANITLAR[SINIFLAR[i]]["ad"], "oran": float(p[i])}
                   for i in sira[:3]]
    return olasiliklar, benzerlik


app = FastAPI(title="Tarihi Anıt Tanıma")


class Istek(BaseModel):
    goruntu: str


@app.get("/")
def ana_sayfa():
    return FileResponse(APP / "static" / "index.html")


@app.get("/api/anitlar")
def anitlar():
    return {"siniflar": SINIFLAR, "anitlar": ANITLAR}


@app.get("/api/foto/{sinif}")
def foto(sinif: str):
    if sinif not in SINIFLAR:
        raise HTTPException(404, "Böyle bir anıt yok")
    dosyalar = sorted((VERI / "egitim" / sinif).glob("*.jpg"))
    if not dosyalar:
        raise HTTPException(404, "Fotoğraf bulunamadı")
    return FileResponse(dosyalar[0], media_type="image/jpeg")


@app.post("/api/tani")
def tani(istek: Istek):
    try:
        ham = base64.b64decode(istek.goruntu.split(",", 1)[-1])
        bgr = cv2.imdecode(np.frombuffer(ham, np.uint8), cv2.IMREAD_COLOR)
    except Exception:
        bgr = None
    if bgr is None:
        raise HTTPException(400, "Görüntü okunamadı")

    h, w = bgr.shape[:2]
    if w > 640:
        bgr = cv2.resize(bgr, (640, int(h * 640 / w)), interpolation=cv2.INTER_AREA)

    t0 = time.perf_counter()
    olasiliklar, benzerlik = derin_tani(bgr)
    t1 = time.perf_counter()
    orb_sonuc = orb_tani(bgr)
    t2 = time.perf_counter()

    en_iyi = olasiliklar[0]
    return {
        "sonuc": {"sinif": en_iyi["sinif"], "guven": en_iyi["oran"],
                  "emin": en_iyi["oran"] >= GUVEN_ESIGI,
                  "anit_var": benzerlik >= BENZERLIK_ESIGI,
                  "benzerlik": benzerlik, "benzerlik_esigi": BENZERLIK_ESIGI},
        "olasiliklar": olasiliklar,
        "orb": orb_sonuc,
        "sure": {"derin_ms": round((t1 - t0) * 1000), "orb_ms": round((t2 - t1) * 1000)},
    }


if __name__ == "__main__":
    print("\n  Tarayıcıda aç:  http://localhost:8000\n")
    uvicorn.run(app, host="127.0.0.1", port=8000)
