# Model dokümantasyonu / Model documentation

**[Türkçe](#türkçe)** · **[English](#english)**

## Türkçe

Bu belge, robotu kaldıran sinir ağını anlatıyor: ne gördüğünü, ne komut verdiğini, nasıl
eğitildiğini, ne kadar başarılı olduğunu ve ESP32-C3 üzerinde nasıl çalıştığını. Kurulum
ve kalibrasyon için [README](../README.md)'ye bakın.

### Özet

| | |
|---|---|
| Yöntem | PPO (Brax), MuJoCo MJX ile GPU'da 2048 paralel simülasyon |
| Ağ | MLP 10 → 64 → 64 → 2, tanh |
| Kontrol hızı | 50 Hz (fizik ve IMU 500 Hz) |
| Kartta kullanılan model | `sim/runs/v4_simultaneous/params.pkl`, 26,5 milyon adım (~36 dk, GTX 1650) |
| Simülasyonda başarı | 99 / 100 deneme, ortanca kalkış 1,30 s |
| Kartta hesap süresi | 1,1 ms (160 MHz'de ölçüldü; firmware 80 MHz'de çalışıyor, ~2 ms beklenir), sabit noktalı aritmetik |

### Gözlem (10 değer)

| İndis | Değer | Kaynak |
|---|---|---|
| 0–2 | "yukarı" vektörü, gövde ekseninde | Mahony filtresi (Kp = 2, Ki = 0), IMU'dan |
| 3–5 | açısal hız × 0,25 | gyro (rad/s), kalibre edilmiş |
| 6–7 | bir önceki eylem | modelin kendi çıktısı |
| 8–9 | iki önceki eylem | modelin kendi çıktısı |

Gövde ekseni: X alttaki servonun (J1) ekseni, Y üstteki servonun (J2) ekseni (kollar
dikken), Z yukarı. Robotun yönü (yaw) gözlemde yok; robot buna ihtiyaç duymuyor. Girdiler
eğitimde öğrenilen ortalama ve standart sapma ile normalize ediliyor.

### Eylem (2 değer)

Her biri [−1, 1] aralığında, ±80°'lik eklem hedefine çevriliyor: J1 (alttaki servo) ve
J2 (üstteki servo). Ağın son katmanı tanh, kartta deterministik çıktı (ortalama)
kullanılıyor.

### Ödül

Her kontrol adımında:

```
r_up    = 0,5 · (taban_dikliği + 1)           taban_dikliği = gövde Z'sinin dünya Z'siyle iç çarpımı
dik     = r_up⁴
r_kol   = 0,5 · (kol_dikliği + 1)
ödül    = r_up + r_kol
        − 0,3 · Σ(Δa)²  − 0,05 · Σ|Δa|          ani komut değişimi
        − 0,01 · tork²                           (servo torku / sınırı)², adım içinde ortalama
        − 0,02 · dik · Σω²                       dik dururken dönme
```

Kol ödülü tabandan bağımsız (v4). Önceki modelde (v3) kol ödülü `dik` ile çarpılıyordu;
model önce tabanı kaldırıp kolu sonra düzeltiyordu. Kalkışın sonunda kolu tek hareketle
dikleştirmeyi firmware üstleniyor (aşağıda). Ani komut değişimi cezası ilk modeldeki
saniyede 25 kezlik titremeyi ortadan kaldırdı.

### Bölümler

- 8 s (400 adım). Robot 20 cm yükseklikten bırakılıyor: %85'inde rastgele bir yönde,
  %15'inde neredeyse dik.
- **İlk 0,8 s:** servolar merkezde bekliyor, modelin eylemleri yok sayılıyor ve eylem
  geçmişi sıfırlanıyor. Firmware de aynısını yapıyor: robot düşer, durur, model ancak
  sonra devreye girer.
- **İtmeler:** bölümlerin %60'ında 2–5 s arasında rastgele bir darbe (0,3–1,2 N, 40–150 ms).
- Başarı ölçütü: hem taban hem kol dikliği > 0,95.

### Simülasyon modeli ve rastgeleleştirme

Robot, `cad/selfstanding_v3` parçalarının meshlerinden kuruluyor (`sim/robot.xml`,
toplam 110 g, MG90S servolar 13,4 g). Her bölümde şu değerler yeniden çekiliyor:

| Ne | Aralık |
|---|---|
| Her parçanın kütlesi | ×0,85 – ×1,2 |
| Tabanın ağırlık merkezi | X, Y ±4 mm, Z ±2 mm |
| Zemin sürtünmesi | 0,4 – 1,2 |
| Eklem sönümü ve sürtünmesi | ×0,5 – ×2 |
| Servo torku | 0,06 – 0,18 N·m |
| Servo en yüksek hızı | 6 – 11 rad/s |
| Servo P / D kazancı | 1,5 – 5 / 0,002 – 0,01 |
| Servo ölü bölgesi | 0 – 0,03 rad |
| Servo sıfır kayması | ±0,05 rad |
| Servo gecikmesi | 0 – 24 ms |
| Gyro gürültüsü / sapması | 0,01 – 0,06 rad/s / ±0,03 rad/s |
| İvmeölçer gürültüsü | 0,05 – 0,4 m/s² |
| IMU montaj eğikliği | σ = 2° |

Servo modeli: P-D kontrol, tork sınırı, hızla düşen tork eğrisi, ölü bölge ve gecikme.
IMU modeli: 44 Hz alçak geçiren filtre (MPU6050 DLPF), gürültü, sapma; ardından
firmware'deki Mahony filtresinin aynısı. Fizik: 500 Hz, `implicitfast` integratör,
temas zaman sabiti 0,01 s.

### Eğitim

```bash
cd sim
../.venv/bin/python train_mjx.py --name v4_simultaneous --steps 25000000
```

| PPO ayarı | Değer |
|---|---|
| Paralel ortam | 2048 |
| Unroll / batch / minibatch | 20 / 256 / 32 |
| Güncelleme / batch | 4 |
| Öğrenme hızı | 3e-4 |
| Entropi katsayısı | 1e-3 |
| γ / GAE λ | 0,99 / 0,95 |
| Clip ε | 0,2 |
| Değer ağı | 128 → 128 |
| Gözlem normalizasyonu | açık |

Eğitim yaklaşık 8–13 milyon adımda doyuma ulaşıyor. Kartta kullanılan model eğitimin
sonundaki kayıt, 26,5 milyon adım (başlangıçtaki derleme dahil 2169 s).

### Sonuçlar (simülasyon)

| Test | Sonuç |
|---|---|
| Eğitimdeki değerlendirme, 26,5 M adım (128 ortam) | ödül 738, dik + kol yukarı süre oranı 0,87 (bekleme ve itmeler dahil) |
| `evaluate.py`, CPU modeli, 100 deneme | %99 başarı, ortanca kalkış 1,30 s (v3: %100, 1,13 s) |
| `stress_test.py`, sabit tork 0,08 ve 0,12 N·m | %96,5–98,4 (v3: iki yandan da %100) |

Aşağıdaki hız sınırı tablosu v3 modeliyle ölçüldü.

Firmware'deki servo hız sınırının etkisi (`replay_side.py`, beş farklı yatış):

| Hız sınırı | Kalkış süresi |
|---|---|
| sınırsız | 0,2 s |
| 400°/s | 0,25 s |
| 150°/s | 0,5 – 0,7 s |
| 100°/s | 0,75 – 1,0 s |
| 80°/s (firmware varsayılanı) | 0,9 – 1,2 s |
| 60°/s | 1,2 – 1,5 s, beşinden de kalkıyor |
| 40°/s | bir yatıştan kalkamıyor |

### Kartta çalıştırma

`sim/export_policy.py`, ağırlıkları ve normalizasyon değerlerini
`firmware/src/policy_weights.h` dosyasına yazıyor. ESP32-C3'te kayan nokta birimi
olmadığı için ağ sabit noktalı çalışıyor (`firmware/src/policy.h`):

- Normalize girdiler Q9 (int16, ±64), ara katmanlar Q12 (int16, ±8).
- Ağırlıklar int16, her katmanın kendi ölçeğiyle; toplamalar int64.
- tanh, 513 girişli bir tablodan doğrusal aradeğerlemeyle hesaplanıyor.
- Python ile fark en fazla 5,1e-4 (`firmware/test_host/test_policy.cpp`, sınır 5e-3).

Firmware modeli yalnızca robot düşüp 0,5 s hareketsiz kaldıktan sonra çalıştırıyor. Her
kalkışta eylem geçmişini sıfırlıyor. Servoya, son iki eylemin ortalamasını ±80°'ye
çevirip gönderiyor. Hedefleri 80°/s ile sınırlıyor ve üstteki servoyu alttakinden bir
adım (20 ms) sonra başlatıyor.

Model dik durduğunda eklemleri nötrden ~6° ve −10° uzakta tutuyor; eskiden robot
kalktıktan 1 s sonra nötre dönüyordu ve bu ikinci bir hareket gibi görünüyordu. Şimdi
taban dikleşirken (dikliği 0,60'tan 0,95'e çıkarken) servo hedefi modelinkinden nötre
doğru kayıyor (`config.h`: `FADE_LO`, `FADE_HI`), kalkış tek hareketle dik bitiyor.
Robot geri eğilirse kontrol yine modele geçiyor. Simülasyonda altı farklı yatıştan
hepsi 0,86–0,92 s'de tamamen dik, zayıf servoyla da.

### Gerçek robotta öğrendiklerimiz

- **Modelin hafızası yok.** Gözlem yalnızca anlık duruş ve son iki eylem. Bir hareket
  gerçekte işe yaramazsa robot kıpırdamaz, gözlem değişmez, model aynı komutu vermeye
  devam eder ve takılı kalır.
- **Bir yanda kalkıp öbür yanda takılıyorsa** sorun büyük ihtimalle donanım
  eşlemesidir. Bizde iki servonun pinleri yer değiştirmişti. Simülasyonda servo veya
  IMU yönünü ters çevirerek yaptığımız denemeler bunu yakalayamadı; README'deki eğme
  testi yakaladı.
- **Ağırlık:** İlk tahmin 98 g'dı, gerçek robot 110 g çıktı ve servolar MG90S'ydi
  (SG90'dan ağır). Model gerçek değerlerle yeniden eğitildi; servo torku aralığı da
  aşağı genişletildi.
- **Güç:** MT3608 kalkış akımını karşılayamıyor. Simülasyonda bu yok, servo torku
  aralığının alt ucu bunu kısmen temsil ediyor.

### Sınırlamalar

- Yalnızca düz ve sert zeminde eğitildi.
- Servo ve IMU modelleri yaklaşık. Gerçek MG90S'nin dişli boşluğu ve gerilim düşüşü
  ayrıca modellenmedi.
- Simülasyondaki zayıf servo testi, gerçek robottaki takılmayı yeniden üretmedi.
  Simülasyonda geçen bir model gerçekte yine de takılabilir.

---

## English

This document describes the neural network that gets the robot up: what it sees, what it
commands, how it was trained, how well it does and how it runs on the ESP32-C3. For
building and calibrating the robot, see the [README](../README.md).

### Summary

| | |
|---|---|
| Method | PPO (Brax), 2048 parallel simulations on the GPU with MuJoCo MJX |
| Network | MLP 10 → 64 → 64 → 2, tanh |
| Control rate | 50 Hz (physics and IMU at 500 Hz) |
| Policy on the board | `sim/runs/v4_simultaneous/params.pkl`, 26.5 M steps (~36 min, GTX 1650) |
| Success in simulation | 99 / 100 runs, median rise 1.30 s |
| Inference on the board | 1.1 ms (measured at 160 MHz; the firmware runs at 80 MHz, ~2 ms expected), fixed-point arithmetic |

### Observation (10 values)

| Index | Value | Source |
|---|---|---|
| 0–2 | "up" vector in the body frame | Mahony filter (Kp = 2, Ki = 0) on the IMU |
| 3–5 | angular rate × 0.25 | gyro (rad/s), calibrated |
| 6–7 | previous action | the policy's own output |
| 8–9 | action before that | the policy's own output |

Body frame: X is the lower servo's (J1) axis, Y the upper servo's (J2) axis with the links
upright, Z up. Heading (yaw) is not observed; the robot does not need it. Inputs are
normalised with the mean and standard deviation learned during training.

### Action (2 values)

Each in [−1, 1], mapped to a ±80° joint target: J1 (lower servo) and J2 (upper servo).
The last layer is tanh; the board uses the deterministic output (the mean).

### Reward

At every control step:

```
r_up    = 0.5 · (base_up + 1)                 base_up = body Z · world Z
upright = r_up⁴
r_arm   = 0.5 · (arm_up + 1)
reward  = r_up + r_arm
        − 0.3 · Σ(Δa)²  − 0.05 · Σ|Δa|          sudden action changes
        − 0.01 · torque²                         (servo torque / limit)², averaged over the step
        − 0.02 · upright · Σω²                   spinning while upright
```

The arm term does not depend on the base (v4). In the previous policy (v3) it was
multiplied by `upright`, and the policy raised the base first and straightened the arm
afterwards. Ending the rise straight in one motion is done by the firmware (below). The penalty on sudden action
changes removed the 25 Hz dither of the first policy.

### Episodes

- 8 s (400 steps). The robot is dropped from 20 cm: 85 % in a random orientation, 15 %
  nearly upright.
- **First 0.8 s:** the servos hold neutral, the policy's actions are ignored and the
  action history is zero. The firmware does the same: the robot falls, lies still, and
  only then does the policy take over.
- **Pushes:** in 60 % of episodes, a random knock between 2 and 5 s (0.3–1.2 N, 40–150 ms).
- Success: both base and arm uprightness > 0.95.

### Simulation model and randomisation

The robot is built from the meshes of the `cad/selfstanding_v3` parts (`sim/robot.xml`,
110 g in total, MG90S servos at 13.4 g). Every episode draws new values for:

| What | Range |
|---|---|
| Mass of each part | ×0.85 – ×1.2 |
| Base centre of mass | X, Y ±4 mm, Z ±2 mm |
| Floor friction | 0.4 – 1.2 |
| Joint damping and friction | ×0.5 – ×2 |
| Servo torque | 0.06 – 0.18 N·m |
| Servo top speed | 6 – 11 rad/s |
| Servo P / D gain | 1.5 – 5 / 0.002 – 0.01 |
| Servo dead band | 0 – 0.03 rad |
| Servo zero offset | ±0.05 rad |
| Servo latency | 0 – 24 ms |
| Gyro noise / bias | 0.01 – 0.06 rad/s / ±0.03 rad/s |
| Accelerometer noise | 0.05 – 0.4 m/s² |
| IMU mounting tilt | σ = 2° |

Servo model: P-D control, torque limit, a torque curve that falls with speed, dead band and
latency. IMU model: 44 Hz low-pass (the MPU6050 DLPF), noise and bias, then the same Mahony
filter as the firmware. Physics: 500 Hz, `implicitfast` integrator, 0.01 s contact time
constant.

### Training

```bash
cd sim
../.venv/bin/python train_mjx.py --name v4_simultaneous --steps 25000000
```

| PPO setting | Value |
|---|---|
| Parallel environments | 2048 |
| Unroll / batch / minibatches | 20 / 256 / 32 |
| Updates per batch | 4 |
| Learning rate | 3e-4 |
| Entropy cost | 1e-3 |
| γ / GAE λ | 0.99 / 0.95 |
| Clip ε | 0.2 |
| Value network | 128 → 128 |
| Observation normalisation | on |

Training saturates at about 8–13 M steps. The policy on the board is the final
checkpoint, 26.5 M steps (2169 s including the initial compile).

### Results (simulation)

| Test | Result |
|---|---|
| Training evaluation at 26.5 M steps (128 envs) | reward 738, fraction of time upright with arm up 0.87 (including the settle phase and pushes) |
| `evaluate.py`, CPU model, 100 runs | 99 % success, median rise 1.30 s (v3: 100 %, 1.13 s) |
| `stress_test.py`, fixed torque 0.08 and 0.12 N·m | 96.5–98.4 % (v3: 100 % from both sides) |

The speed-limit table below was measured with the v3 policy.

Effect of the firmware's servo speed limit (`replay_side.py`, five lying poses):

| Speed limit | Rise time |
|---|---|
| none | 0.2 s |
| 400°/s | 0.25 s |
| 150°/s | 0.5 – 0.7 s |
| 100°/s | 0.75 – 1.0 s |
| 80°/s (firmware default) | 0.9 – 1.2 s |
| 60°/s | 1.2 – 1.5 s, gets up from all five |
| 40°/s | fails from one pose |

### Running on the board

`sim/export_policy.py` writes the weights and the normalisation constants to
`firmware/src/policy_weights.h`. The ESP32-C3 has no floating-point unit, so the network
runs in fixed point (`firmware/src/policy.h`):

- Normalised inputs in Q9 (int16, ±64), hidden layers in Q12 (int16, ±8).
- int16 weights with one scale per layer; int64 accumulators.
- tanh from a 513-entry table with linear interpolation.
- At most 5.1e-4 away from Python (`firmware/test_host/test_policy.cpp`, limit 5e-3).

The firmware runs the policy only after the robot has fallen and lain still for 0.5 s.
It resets the action history at every rise. The servo target is the average of the last
two actions, scaled to ±80°. Targets are limited to 80°/s, and the upper servo starts one
step (20 ms) after the lower one.

Standing, the policy holds the joints ~6° and −10° off neutral; the robot used to go back
to neutral 1 s after rising, which looked like a second move. Now, while the base comes
up (its uprightness from 0.60 to 0.95), the servo target fades from the policy's to
neutral (`config.h`: `FADE_LO`, `FADE_HI`), so the rise ends straight in one motion. If
the robot tips back, the policy gets control back. In simulation all six lying poses end
fully straight in 0.86–0.92 s, also with weak servos.

### What the real robot taught us

- **The policy has no memory.** It sees only the current pose and its last two actions.
  If a move does not work in reality, the robot does not move, the observation does not
  change, the policy keeps sending the same command and stays stuck.
- **If it gets up from one side but sticks on the other,** suspect the hardware mapping.
  Our two servo pins were swapped. Flipping servo or IMU signs in simulation did not
  reproduce it; the tilt test in the README found it.
- **Mass:** the first estimate was 98 g; the real robot weighs 110 g with MG90S servos
  (heavier than SG90). The policy was retrained with the real values and a lower servo
  torque range.
- **Power:** the MT3608 cannot supply the rising current. The simulation has no supply
  model; the low end of the servo torque range stands in for it in part.

### Limitations

- Trained on a flat, hard floor only.
- Servo and IMU models are approximate. Gear backlash and supply voltage sag of the real
  MG90S are not modelled.
- The weak-servo test in simulation did not reproduce the real robot getting stuck. A
  policy that passes in simulation can still get stuck in reality.
