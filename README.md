# Uydu İzi Tespiti ve Yörünge Tahmini

Teleskop görüntülerindeki uydu izlerini tespit eden, izi gerçek uydularla eşleştirip yörüngesini tahmin eden bir sistem.

![Demo](docs/demo.gif)

```
Simüle teleskop → etiketli sentetik görüntüler → tespit modeli → TLE/SGP4 eşleştirme → uydu kimliği + yörünge
```

## Durum

| Adım | İçerik | Durum |
|---|---|---|
| 1 | Sentetik görüntü üretici + 5000 görüntülük veri seti | ✅ |
| 2 | Tespit: Hough + YOLO-OBB + U-Net, karşılaştırma | ✅ |
| 3 | TLE/SGP4 ile uydu kimliği ve yörünge tahmini | ✅ |
| 4 | Gerçek teleskop görüntüleriyle test (sentetikten gerçeğe) | ✅ |
| 5 | ROS 2 + Gazebo ile alt-az teleskop montürü ve uydu takibi (PID) | ✅ |

## Sentetik veri

Görüntüler fiziksel bir modelle üretilir: gökyüzü arka planı, PSF'li yıldızlar, Poisson + okuma gürültüsü. Uydu izlerinin yanında modeli yanıltmak için meteor, uçak, kozmik ışın ve sıcak piksel de eklenir. Etiketler otomatik üretilir.

![Sınıflar](docs/step1_3_gallery.png)

- **Veri seti:** 5000 görüntü (4000 / 500 / 500), yaklaşık 50 saniyede üretilir
- **Etiketler:** YOLO-OBB (yönlendirilmiş kutu), sınıf/instance maskeleri, JSON meta
- **Ayarlar:** tüm aralıklar [`sim/config.yaml`](sim/config.yaml) içinde

![Veri seti doğrulaması](docs/step1_4_obb_check.png)

## Tespit

| Yöntem (test seti) | Precision | Recall | F1 | Meteor/uçak → "uydu" hatası |
|---|---|---|---|---|
| Hough (klasik) | 0.85 | 0.97 | 0.90 | 59 |
| YOLO11n-OBB | **0.95** | 0.94 | 0.94 | **1** |
| U-Net (sıfırdan, ham 16-bit girdi) | 0.93 | **0.98** | **0.96** | 18 |

Hough düz çizgileri iyi buluyor ama ne olduklarını ayırt edemiyor. YOLO-OBB sınıf karışmasını neredeyse sıfırlıyor; U-Net ise ham sensör verisini gördüğü için en sönük izlerde bile en yüksek tespit oranına ulaşıyor.

![Karşılaştırma](docs/step2_compare.png)

## Kimlik ve yörünge

Gerçek TLE kataloğundan (~15.800 aktif uydu) görüş alanından geçen uydular SGP4 ile hesaplanıp sentetik karelere yerleştirilir. Tespit edilen iz, o anda kadrajın yakınındaki adaylarla doğrultusuna göre eşleştirilir; izin uç noktaları TLE'nin zaman hatasını düzeltmek için kullanılır.

- **Kimlik:** U-Net'in bulduğu 129 izin 129'u doğru uyduya bağlandı (kare başına ~100 aday); 10 s zaman ve 180″ yönelim hatasına dayanıklı
- **Tahmin:** 3 günlük TLE ile hata ~600″; tek bir 2 s'lik kareyle düzeltince 10 dakika boyunca ~5–8″

![Konum tahmini](docs/step3_4_predict.png)

## Gerçek görüntüler

Yalnızca sentetik veriyle eğitilen dedektörler, hiç görmedikleri gerçek akıllı teleskop görüntülerinde ([StreaksYoloDataset](https://doi.org/10.5281/zenodo.14047944), Parisot & Jaziri, CC BY 4.0; test bölümü, 333 görüntü / 225 iz) denendi.

| Yöntem | Precision | Recall | F1 |
|---|---|---|---|
| Hough | 0.12 | 0.69 | 0.20 |
| YOLO11n-OBB | **0.90** | 0.71 | 0.79 |
| U-Net | 0.89 | **0.74** | **0.81** |

Öğrenen modeller gerçeğe büyük ölçüde taşınıyor; Hough ise JPEG gürültüsünde çok sayıda yanlış çizgi buluyor.

![Gerçek veri](docs/step4_real.png)

## Montür ve takip

İki eksenli alt-az montür (eksen dinamiği, motor ivme/hız sınırı, sürtünme, enkoder) 100 Hz PID ile kimliği bulunan uyduyu takip eder. Aynı model hem çevrimdışı deneyde hem ROS 2 paketinde (`ros2/src/telescope_mount`: URDF, hedef yayıncısı, montür simülatörü, RViz) kullanılır. Gazebo sürümünde fizik Gazebo'da, motorlar `ros2_control` tork arayüzüyle sürülür; PID 500 Hz'de çalışır.

- **Kontrol hatası** (montür − hedef): PD 1.4″, PID 0.4″; toplam hatayı belirleyen kontrol değil, hedef tahmini
- **119 uydu, 60 s:** düzeltilmiş hedefle toplam hata ~7″; ham TLE ile ~590″. Başucundan geçen uydu azimut hız sınırına takılır
- **Gazebo:** kontrol hatası 0.01″, toplam 2.0″ (örnek geçiş); düğümler arası ~15 ms gecikme zaman damgasıyla ileri kestirilerek giderildi

![Takip](docs/step5_tracking.png)

**Neden ROS 2 ve Gazebo?** İlk dört adım "uydu nerede olacak?" sorusunu cevaplıyor; bir teleskop için asıl soru "teleskobu oraya çevirip uyduyu kadrajda tutabilir miyim?". Bunu motor gücü, eylemsizlik, sürtünme ve gecikme olmadan cevaplamak mümkün değil. Gazebo montürü fiziksel bir cisim olarak simüle ediyor; ROS 2 ise gerçek robot ve teleskop sistemlerinde kullanılan iletişim katmanı. Böylece formülde görünmeyen sorunlar ortaya çıktı ve çözüldü: başucu problemi, integral doyması, ~15 ms mesaj gecikmesinin yarattığı ~25″ hata. Gerçek montüre geçerken yalnızca Gazebo'nun yerine motor sürücüsü takılır; hedef yayıncısı ve PID düğümü aynen kalır.

![ROS 2](docs/step5_ros2.png)

## Geliştirme notları

- **Döngüyü kapatmak:** Gazebo'ya kamera sensörü ekleyip montür dönerken canlı görüntüde U-Net ile izi bulmak (şu an hedef yol önceden hesaplanıyor)
- **Gerçek veriye uyum:** StreaksYoloDataset'in eğitim bölümüyle ince ayar; sentetik gürültü modeline JPEG sıkıştırma ve istifleme etkisi eklemek
- **Daha iyi tahmin:** birden fazla kareyle yörünge düzeltmesi (yalnız iz boyu değil, dik yönde de)
- **GEO modu:** yıldız takibi kapalı çekim (GEO nokta, yıldızlar iz); ekvatoral montürle başucu problemini karşılaştırmak
- **Gerçek donanım:** küçük bir step motorlu montürle `ros2_control` donanım eklentisi yazıp aynı düğümleri gerçek gökyüzünde denemek
- **Veri biçimi:** FITS kaydetme ve gerçek CCD (16-bit ham) arşiv görüntüleriyle test

## Kullanım

```bash
pip install -r requirements.txt
python3 sim/sky_sim.py --seed 0 --n 12 --grid          # örnek görüntüler
python3 sim/make_dataset.py --n 5000 --out data/dataset # veri seti
python3 sim/dataset_report.py --data data/dataset       # doğrulama + istatistik
python3 detect/hough_baseline.py --split test           # Hough değerlendirmesi
python3 detect/train_yolo.py --epochs 60                # YOLO-OBB eğitimi (torch + ultralytics)
python3 detect/yolo_predict.py --split test             # YOLO değerlendirmesi
python3 detect/unet.py --epochs 30                      # U-Net eğitimi
python3 detect/unet_predict.py --split test             # U-Net değerlendirmesi
python3 detect/make_demo.py                             # demo GIF
python3 orbit/sky_map.py                                # görünür uydular (skyfield)
python3 orbit/real_passes.py --n 200                    # gerçek geçişlerden kareler
python3 orbit/identify.py                               # izden uydu kimliği
python3 orbit/predict.py                                # sonraki konum tahmini
python3 real/evaluate_real.py --data <StreaksYoloDataset>/test  # gerçek görüntüler
python3 mount/track_sim.py                              # montür takibi (çevrimdışı)
```

ROS 2 (Humble):

```bash
cd ros2 && colcon build --symlink-install && source install/setup.bash
ros2 launch telescope_mount track.launch.py             # RViz'de montür uyduyu takip eder
ros2 launch telescope_mount gazebo.launch.py            # Gazebo fiziğiyle (gazebo_ros, ros2_control)
```
