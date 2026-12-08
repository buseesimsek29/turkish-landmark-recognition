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
2. Yeni fotoğrafın vektörü, 80 eğitim fotoğrafının vektörleriyle karşılaştırılır ve en yakın komşuya kosinüs benzerliği ölçülür.
3. Benzerlik **0.58** eşiğinin altındaysa fotoğrafta tanınan bir anıt olmadığı kabul edilir.

İki yöntem denenmiştir:

| Yöntem | Anıtların en düşüğü (test seti) | Anıt olmayanların en yükseği* | Aradaki boşluk |
|---|---|---|---|
| Ortalama (anıt merkezi) | 0.644 | 0.615 | 0.029 |
| **En yakın komşu** | **0.602** | **0.556** | **0.046** |

\* Kolezyum hariç (ortalama yönteminde 0.739, en yakın komşuda 0.669).

Ortalama yöntemi, havadan ve gece çekilmiş bir Anıtkabir fotoğrafını reddettiği için en yakın komşu yöntemi seçilmiştir.

![Açık küme analizi](sonuclar/acik_kume_analizi_knn.png)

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

<img width="1513" height="703" alt="image" src="https://github.com/user-attachments/assets/a2f99c63-926f-4ff4-9e0d-698e3bd54af6" />


<img width="1511" height="726" alt="image" src="https://github.com/user-attachments/assets/94522cee-d788-4373-95a0-4768c3380bf1" />


<img width="1515" height="722" alt="image" src="https://github.com/user-attachments/assets/c32ca7e8-6bd0-4b82-a0c2-61324270f911" />

<img width="1498" height="722" alt="image" src="https://github.com/user-attachments/assets/041f12c0-d778-4cff-b03d-1ca2364705bd" />



