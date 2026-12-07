import cv2
import numpy as np

def oku(yol):
    """Türkçe karakterli yollarda da çalışan görüntü okuma."""
    return cv2.imdecode(np.fromfile(str(yol), dtype=np.uint8), cv2.IMREAD_COLOR)

def yaz(yol, img):
    ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 90])
    buf.tofile(str(yol))

def on_isle(img, clahe=True, filtre=None):
    """
    Gri tonlama + (isteğe bağlı) CLAHE + (isteğe bağlı) gürültü filtresi.
    filtre: None, "gauss", "medyan" veya "bilateral"
    """
    g = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    if clahe:
        g = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(g)
    if filtre == "gauss":
        g = cv2.GaussianBlur(g, (5, 5), 0)
    elif filtre == "medyan":
        g = cv2.medianBlur(g, 5)
    elif filtre == "bilateral":
        g = cv2.bilateralFilter(g, 9, 75, 75)
    return g
