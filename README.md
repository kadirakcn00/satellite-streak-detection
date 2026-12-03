# Uydu İzi Tespiti ve Yörünge Tahmini

Teleskop görüntülerinde uydu izlerini tespit eden ve tespit edilen izi gerçek uydularla eşleştirip yörüngesini tahmin eden bir sistem.

```
Simüle teleskop → sentetik gökyüzü görüntüleri (otomatik etiketli)
               → tespit modeli → iz parametreleri
               → TLE/SGP4 ile uydu eşleştirme → kimlik + yörünge tahmini
```

## Durum

| Adım | İçerik | Durum |
|---|---|---|
| 1 | Sentetik görüntü üretici (arka plan, gürültü, yıldızlar, uydu izleri, şaşırtmacalar, otomatik etiket) + 5000 görüntülük veri seti | ✅ |
| 2 | Tespit: klasik baseline (Hough) + derin öğrenme modeli, karşılaştırma | ⏳ |
| 3 | TLE/SGP4 ile uydu kimliği ve yörünge tahmini | ⏳ |
| 4 | Gerçek arşiv görüntüleriyle test | ⏳ |
| 5 | ROS 2 + Gazebo: alt-az teleskop montürü ile uydu takibi | ⏳ |

## Sentetik görüntü üretici

Her görüntü fiziksel katmanların toplamıdır: gökyüzü arka planı, Gauss PSF'li yıldızlar (güç yasası parlaklık dağılımı), PSF ile bulanıklaşmış uydu izi, Poisson foton gürültüsü + okuma gürültüsü. Her nesnenin gerçek konumu bilindiği için etiketler (uç noktalar, bounding box, piksel maskesi) otomatik üretilir.

![Adım 1.1 doğrulama](docs/step1_1_check.png)

### Rastgeleleştirme

Her görüntünün parametreleri [`sim/config.yaml`](sim/config.yaml) içindeki aralıklardan örneklenir: gökyüzü parlaklığı, eğim, okuma gürültüsü, seeing (PSF FWHM), yıldız sayısı ve iz sayısı (0–3). İz parlaklığı piksel başına tepe SNR olarak tanımlanır ve 1–50 arasında log-uniform örneklenir (meteor ve uçak aralıklarıyla örtüşür, böylece model "parlaksa uydu değildir" gibi bir kısayol öğrenemez), böylece zor (sönük) örnekler veri setinde bol bulunur. İzler görüntü kenarından taşabilir; görünen kısım etiketlenir ve `truncated` olarak işaretlenir. Görüntülerin yaklaşık %25'inde hiç iz yoktur.

![Rastgele örnekler](docs/step1_2_grid.png)

![SNR'a göre iz görünürlüğü](docs/step1_2_snr_strip.png)

### Şaşırtmacalar

Model yalnızca "parlak çizgi = uydu" diye öğrenmesin diye, uydu izine benzeyen ama uydu olmayan nesneler de üretilir. Bunlar uydu izlerinden bağımsız örneklenir, yani izsiz görüntülerde de bulunurlar.

| Sınıf | Kaynağı | Görünüşü | Ayırt edici özellik |
|---|---|---|---|
| Uydu izi | Güneş ışığını yansıtan uydu | Düz, sabit parlaklık ve genişlik | — |
| Meteor | Atmosferde yanan toz/taş | Kısa, çok parlak, parlaklığı iz boyunca yükselip söner | Değişken parlaklık, ortada kalınlaşma |
| Uçak | Seyir ışıkları + strob | Paralel çizgiler, biri kesikli | Birden fazla paralel iz, periyodik yanıp sönme |
| Kozmik ışın | Dedektöre çarpan yüksek enerjili parçacık | 1–10 piksellik keskin çizgicik | Optikten geçmez → PSF yok, çok keskin |
| Sıcak piksel | Dedektör kusuru | Tek parlak piksel | Tek piksel, PSF yok |

![Sınıf galerisi](docs/step1_3_gallery.png)

![Şaşırtmacalı örnekler](docs/step1_3_grid.png)

Her görüntü için kaydedilen etiketler:

| Dosya | İçerik |
|---|---|
| `sky_XXXX.npy` | Ham görüntü (float32, elektron) |
| `sky_XXXX.json` | Çizgisel nesneler (sınıf, uç noktalar, bbox, SNR, `truncated`), kozmik ışın ve sıcak piksel listeleri, sahne parametreleri |
| `sky_XXXX_mask.png` | Instance maske (piksel değeri = nesne id) |
| `sky_XXXX_class.png` | Sınıf maskesi (0 arka plan, 1 uydu, 2 meteor, 3 uçak, 4 kozmik ışın, 5 sıcak piksel) |

![Doğrulama görseli](docs/step1_3_check.png)

```bash
pip install -r requirements.txt
python3 sim/sky_sim.py --seed 42                       # tek görüntü + doğrulama görseli
python3 sim/sky_sim.py --seed 0 --n 12 --grid          # 12 rastgele görüntü + özet grid
python3 sim/sky_sim.py --snr-strip                     # SNR karşılaştırması
python3 sim/sky_sim.py --gallery                       # sınıf galerisi
```

## Veri seti

5000 görüntü (train 4000 / val 500 / test 500) yaklaşık 50 saniyede üretilir. Her split ayrı bir seed aralığından üretildiği için aynı sahne iki split'e birden düşemez.

```bash
python3 sim/make_dataset.py --n 5000 --out data/dataset
python3 sim/dataset_report.py --data data/dataset --docs docs
```

| Klasör | Format | Kullanım |
|---|---|---|
| `raw/` | 16-bit PNG, elektron (kayıpsız) | U-Net, Hough |
| `images/` | 8-bit PNG, asinh germeli | YOLO, görselleştirme |
| `labels/` | YOLO-OBB (`sınıf x1 y1 … x4 y4`, normalize) | YOLO-OBB |
| `masks_class/` | 8-bit PNG, sınıf id | U-Net (semantik segmentasyon) |
| `masks_inst/` | 8-bit PNG, nesne id | Instance değerlendirmesi |
| `meta/` | JSON | Uç noktalar, SNR, tüm sahne parametreleri |
| `dataset.yaml` | Ultralytics | YOLO eğitimi |

Uzun, ince ve çapraz izler için eksene hizalı kutular neredeyse boş kareler olur. Bu yüzden YOLO etiketleri **yönlendirilmiş kutu (OBB)** olarak üretilir. Aşağıdaki görselde etiketler diskten geri okunup çizilmiştir:

![Veri seti doğrulaması](docs/step1_4_obb_check.png)

![Veri seti istatistikleri](docs/step1_4_stats.png)

Piksellerin %99'dan fazlası arka plan. Bu ciddi sınıf dengesizliği, segmentasyon modelinde ağırlıklı/Dice kaybı kullanmayı gerektirir.

## Gözlem konumu (simülasyon)

DAG — Doğu Anadolu Gözlemevi, Karakaya Tepe, Erzurum (~3170 m)
