# Turkish Landmark Recognition · Tarihi Anıt Tanıma

Türkiye'deki 8 tarihi anıtın fotoğraflardan tanınması için **klasik görüntü işleme (ORB + RANSAC)** ve **derin öğrenme (MobileNetV2 transfer öğrenme)** yöntemlerinin karşılaştırılması. Proje, iki yöntemi yan yana çalıştıran bir web uygulamasıyla tamamlanmıştır.

Görüntü İşleme dersi projesi.

## Sonuçlar

| Yöntem | Test doğruluğu | Süre / görüntü |
|---|---|---|
| ORB + RANSAC (CLAHE + Bilateral) | %41.2 (7/17) | ~1100 ms |
| SIFT + RANSAC (CLAHE + Bilateral) | %47.1 (8/17) | ~1170 ms |
| **MobileNetV2 (transfer öğrenme)** | **%88.2 (15/17)** | **~370 ms** |

![MobileNetV2 karışıklık matrisi](sonuclar/karisiklik_matrisi_derin.png)

### Öne çıkan bulgular

- **Ön işleme:** CLAHE + bilateral filtre, ORB için en iyi sonucu veren ön işleme olmuştur.
- **ORB'nin sınırı:** Parametre optimizasyonu (nfeatures, oran testi, skorlama) doğruluğu %41.2'nin üzerine çıkaramamıştır. Test görüntülerinin çoğunda en yüksek iki skor eşittir (4–8 inlier). ORB aynı sahneyi eşleştirmede güçlü, farklı açı ve ölçekleri genellemede zayıftır.
- **Derin öğrenme:** Yalnızca 10.248 parametre eğitilerek (toplamın %0.45'i) %88.2 test doğruluğuna ulaşılmıştır. ORB'nin tanıyamadığı ölçek farkı ve kalabalık içeren görüntüler doğru sınıflandırılmıştır.
- **Hatalar:** MobileNetV2'nin iki hatası da Ayasofya'nın Sultanahmet Camii olarak tahmin edilmesidir; iki yapı kubbe ve minare yapısı bakımından görsel olarak benzerdir.
- Test seti 17 görüntüden oluştuğu için sonuçlar dikkatli yorumlanmalıdır.

## Anıt olmayan fotoğrafların reddedilmesi (açık küme tanıma)

MobileNetV2 her fotoğrafı 8 anıttan birine atamak zorundadır; anıt içermeyen bir fotoğrafı da en çok benzediği anıta atar. Bu sorunu çözmek için:

1. Her fotoğrafın 1280 boyutlu özellik vektörü (Global Average Pooling çıktısı) çıkarılır.
2. Her anıtın eğitim fotoğraflarının ortalama özellik vektörü (anıt merkezi) hesaplanır.
3. Yeni fotoğrafın en yakın anıt merkezine kosinüs benzerliği ölçülür.
4. Benzerlik **0.63** eşiğinin altındaysa fotoğrafta tanınan bir anıt olmadığı kabul edilir.

| Grup | Kosinüs benzerliği |
|---|---|
| Anıt fotoğrafları (test seti, 17) | en düşük 0.644, ortalama 0.729 |
| Anıt içermeyen fotoğraflar (5) | en yüksek 0.615, ortalama ~0.49 |
| Kolezyum (listede olmayan anıt) | 0.739 |

![Açık küme analizi](sonuclar/acik_kume_analizi.png)

**Sınırlılık:** Yöntem anıt içermeyen fotoğrafları (insan, sokak, iç mekân) ayırt edebilmektedir; ancak listede olmayan ve bir anıtımıza benzeyen yapılar (ör. Kolezyum → Celsus Kütüphanesi) eşiği geçebilmektedir. Eşik az sayıda örnekle belirlendiği için daha fazla örnekle yeniden ayarlanması önerilir.

## Anıtlar

Anıtkabir · Ayasofya · Celsus Kütüphanesi · Galata Kulesi · Kız Kulesi · Nemrut Dağı · Sultanahmet Camii · Sümela Manastırı

## Web uygulaması

FastAPI ile yazılmış sunucu ve tek sayfalık arayüzden oluşur.

- Fotoğraf yükleme (sürükle-bırak) veya bilgisayar kamerasıyla çekme
- MobileNetV2 ve ORB + RANSAC ile eş zamanlı tanıma
- Anıt olmayan fotoğrafların reddedilmesi
- Anıt detay sayfası: genel bilgi, tarihçe (zaman çizelgesi), mimari, konum ve sesli anlatım
- Tanıma analizi: iki yöntemin sonuçları, ORB eşleşme görseli, benzerlik ölçümü
- Keşif modu: fotoğraf yüklemeden anıtların detaylarını inceleme

### Çalıştırma

Proje klasöründe:

```
pip install -r requirements.txt
python app/sunucu.py
```

Ardından tarayıcıda **http://localhost:8000** adresi açılır.

## Proje yapısı

| Klasör / dosya | İçerik |
|---|---|
| `notebooks/01_veri_ve_on_isleme.ipynb` | Veri hazırlama, CLAHE, gürültü filtreleri, ORB anahtar nokta analizi |
| `notebooks/02_orb_eslesme.ipynb` | ORB + RANSAC ile tanıma, parametre optimizasyonu, SIFT karşılaştırması, skor analizi |
| `notebooks/03_derin_ogrenme.ipynb` | MobileNetV2 transfer öğrenme, veri artırma, test sonuçları, açık küme analizi |
| `notebooks/04_demo.ipynb` | Gradio ile ilk prototip |
| `notebooks/ortak.py` | Notebook'larda ortak kullanılan fonksiyonlar |
| `app/` | Web uygulaması (sunucu, arayüz, anıt içerikleri) |
| `veri/` | Eğitim (80) ve test (17) görüntüleri |
| `modeller/` | Eğitilmiş MobileNetV2 modeli |
| `sonuclar/` | Grafikler ve karışıklık matrisleri |


<img width="1920" height="1080" alt="image" src="https://github.com/user-attachments/assets/94797942-9c10-4dad-bd6e-5f4c5093af74" />

<img width="1920" height="1080" alt="image" src="https://github.com/user-attachments/assets/73c3b632-5986-499c-b88b-38c36428d22c" />

<img width="1920" height="1080" alt="image" src="https://github.com/user-attachments/assets/70d53e08-9fa9-41da-bc65-e150e79af5bd" />

<img width="1920" height="1080" alt="image" src="https://github.com/user-attachments/assets/c662a76f-4f94-4ded-88ab-36fe8820517b" />



