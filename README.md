# Self-righting robot

<p align="center">
  <a href="docs/self-righting-demo.mp4"><img src="docs/self-righting-demo.gif" width="320" alt="Robot devrilip kendi kendine kalkıyor / The robot is knocked over and gets back up"></a>
</p>

<p align="center"><b><a href="#türkçe">Türkçe</a></b> · <b><a href="#english">English</a></b></p>

## Türkçe

İki servolu küçük bir robot. Hangi yöne devrilirse devrilsin yere düşer, yarım saniye
bekler ve kolunu kullanarak kendi kendine ayağa kalkar. Kalkma hareketi elle
programlanmadı: MuJoCo simülasyonunda (GPU'da MJX) PPO ile eğitilen bir sinir ağı
öğrendi. Aynı ağ ESP32-C3 üzerinde 50 Hz'de, sabit noktalı aritmetikle çalışıyor
(10 → 64 → 64 → 2, adım başına yaklaşık 2 ms).

Modelin ayrıntıları (gözlem, ödül, eğitim, sonuçlar, karttaki sabit noktalı
hesaplama): [docs/MODEL.md](docs/MODEL.md).

### Ekip

| Kişi | Katkı |
|---|---|
| **Emre** ([@EmreUnsalll](https://github.com/EmreUnsalll)) | Mekanik tasarım: "SelfStanding v3" parçaları (80 × 80 mm taban, elektronik kutusu, uzatılmış üst kol) |
| **Alihan** ([@HiddeNoob](https://github.com/HiddeNoob)) | Devrenin neredeyse tamamı (tasarım ve fiziksel kurulum), yazılım |
| **Ege** ([@bitkicayi](https://github.com/bitkicayi)) | Yazılım, montaj, lehim |

### Klasörler

```
cad/selfstanding_v3/  güncel parçalar (STL + SolidWorks SLDPRT); kapalı üst parça: STL + STEP,
                      upper_link_panel.py ile üretiliyor
cad/stackforce/       çıkış noktası: StackForce "SelfRising 90S" (değiştirilmemiş, GPL-3.0-only)
sim/                  MuJoCo modeli, CPU ve GPU (MJX) ortamları, eğitim, test, dışa aktarma
sim/runs/v5_closed/   karttaki eğitilmiş model (params.pkl)
firmware/             ESP32-C3 için PlatformIO projesi
docs/                 fotoğraflar ve video
tools/serial_bridge.py  seri portu açık tutan köprü (kayıt + komut gönderme)
```

### Donanım

<p align="center">
  <img src="docs/robot-front.jpeg" width="260" alt="Önden">
  <img src="docs/robot-side.jpeg" width="260" alt="Yandan">
</p>

| Parça | Not |
|---|---|
| 2 × MG90S servo | J1 = alttaki servo, J2 = üstteki servo |
| MPU6050 (GY-521) | tablanın üstünde, düz |
| ESP32-C3 SuperMini | |
| TP4056 (USB-C) | LiPo şarj modülü |
| MT3608 | 3,7 V → 5 V yükseltici (aşağıdaki güç notuna bakın) |
| 1S LiPo | |
| 330 µF + 470 µF kondansatör | 5 V ile GND arasında, servolara yakın |

Toplam ağırlık pil dahil **129,4 g**.

#### Bağlantılar

| Nereden | Nereye (ESP32-C3) |
|---|---|
| MPU6050 VCC / GND | 3V3 / GND |
| MPU6050 SDA / SCL | GPIO6 / GPIO7 |
| Alttaki servo (J1) sinyal | **GPIO4** |
| Üstteki servo (J2) sinyal | **GPIO3** |
| Servo artı / eksi | MT3608 çıkışı 5 V / GND |
| ESP32-C3 5V / GND | MT3608 çıkışı 5 V / GND |

Güç yolu: LiPo → TP4056 → MT3608 (5 V) → servolar ve ESP32-C3.

**Güç notu:** İki MG90S, kalkış sırasında yaklaşık 0,3–0,5 s boyunca 1–1,5 A çeker.
MT3608 pratikte 0,6–0,8 A verebiliyor, bu yüzden kalkış sırasında gerilim düşüyor.
Robot yine de çalışıyor, ama hareket biraz gecikebiliyor. Firmware bunu yumuşatıyor:
iki servo aynı anda harekete başlamıyor, servo hızı sınırlı ve CPU 80 MHz'de çalışıyor.
Kalıcı çözüm 2–3 A verebilen bir yükseltici ya da servoları doğrudan LiPo'dan beslemek.

### Firmware

PlatformIO, `espressif32@6.10.0` (sade `espressif32` bu makinede bozuk bir pioarduino
sürümünü çekiyor).

```bash
cd firmware
pio run -t upload
```

Kart açıldığında:
1. Robot yere konup hareketsiz kalana kadar bekler, sonra gyro kalibrasyonunu yapar.
   Elde tutarak açmak sorun değil; bırakınca kalibre olur.
2. Servoları merkeze alır (ikincisi 25 ms sonra) ve kendiliğinden çalışmaya başlar.
   Pille çalışırken bilgisayar ya da komut gerekmez.
3. **AYAKTA → DÜŞÜYOR → KALKIYOR** döngüsü:
   - **AYAKTA:** kollar dik pozisyonda sabit, model çalışmıyor.
   - 45°'den fazla eğilirse **DÜŞÜYOR**: kollar sabit kalır, robot yere düşer.
   - 0,5 s hareketsiz kalırsa **KALKIYOR**: model çalışır, robot kalkar.
   - 1 s dik kalınca tekrar **AYAKTA**.

Eşikler ve süreler `firmware/src/config.h` içinde.

#### Seri port menüsü (115200)

| Tuş | İşlev |
|---|---|
| `?` | yardım: komut listesi ve anlık durum (mod, hız sınırı, kalibrasyon değerleri) |
| `r` | otomatik modu durdur / başlat |
| `n` | servoları merkeze al (otomatik modu durdurur) |
| `o` | servoları kapat |
| `a` / `z` | J1 ±10° |
| `s` / `x` | J2 ±10° |
| `+` / `-` | servo hız sınırı ×1,25 / ×0,8 (hafızada kalır). Varsayılan 80°/s: yaklaşık 1 s'lik, gösteriye uygun sakin bir kalkış. Simülasyonda 60°/s'e kadar her yandan kalkıyor, 40°/s'te bazen kalkamıyor. |
| `c` | gyro kalibrasyonu (robot hareketsizken) |
| `L` | düzlük kalibrasyonu, iki adım (aşağıda) |
| `K` | düzlük kalibrasyonunu sil |
| `i` | IMU telemetrisi |
| `t` | model telemetrisi (mod, yukarı vektörü, komutlar, hesap süresi) |
| `h` | MPU6050'nin ham verisi: ivme, sıcaklık ve gyro register'ları olduğu gibi (int16), yanında g / °C / °/s karşılıkları; sensör eksenlerinde, kalibrasyonsuz |

Kartı USB'den açmak onu resetler. Kayıt almak ve komut göndermek için seri port
köprüsü:

```bash
python tools/serial_bridge.py --log serial.log --fifo serial.cmd
echo -n t > serial.cmd
```

#### Kalibrasyon

Yeni bir robotta ya da IMU, servo veya kablo değiştiğinde sırayla:

1. **Servo sıfırı:** Kollar takılı değilken `n` gönderin, sonra kolları tam dik takın.
   Kalan küçük farkı `SERVO_CENTER_US` ile düzeltin.
2. **Hangi pin hangi servo:** `a` alttaki, `s` üstteki servoyu döndürmeli. Tersse
   `PIN_SERVO1` ve `PIN_SERVO2` değerlerini değiştirin.
3. **Servo yönleri ve IMU eksenleri (eğme testi):** `i` açıkken `a` ×3 gönderin. Robotu,
   orta kolun yattığı tarafa doğru 45° eğin: yukarı vektörünün **+Y** bileşeni artmalı.
   `n`, sonra `s` ×3 gönderin. Robotu üst kolun yattığı tarafa eğin: **X** bileşeni
   **eksi** olmalı. Bu test hangi tarafın "+" olduğunu bilmeyi gerektirmez. Tutmazsa
   `SERVO_DIR`, `IMU_AXIS` ve `IMU_SIGN` değerlerini düzeltin.
4. **Düzlük:** Robotu düz bir yüzeye dik koyun, `K`, sonra `L` gönderin. Yerinde 180°
   çevirip tekrar `L` gönderin. Bu, sensörün X/Y eğikliğini ve Z sapmasını ölçer
   (bizim MPU6050'de −0,14 g idi) ve hafızaya kaydeder.

### Simülasyon ve eğitim

`sim/robot.xml`, `cad/selfstanding_v3` parçalarından kuruluyor
(`sim/prepare_meshes.py`). Eklem eksenleri StackForce montajından ölçüldü; servo
tutucu değişmediği için aynı kaldı. Simülasyonda modellenenler:

- **Servo:** P kontrol, tork sınırı, tork-hız eğrisi, ölü bölge, 0–24 ms gecikme,
  korna kayması.
- **MPU6050:** gürültü, gyro sapması, 44 Hz filtre, montaj eğikliği.
- **Mahony filtresi:** firmware'deki kodun aynısı.
- **Rastgeleleştirme:** kütleler −%15/+%20, tabanın ağırlık merkezi ±4 mm, sürtünme
  0,4–1,2, servo torku 0,06–0,18 N·m, eklem sönümü ve sürtünmesi ×0,5–2.
- **İtmeler:** bölüm ortasında rastgele darbeler.
- Her bölümün ilk 0,8 s'sinde servolar merkezde bekler ve model çalışmaz. Firmware'deki
  "önce düş, dur, sonra kalk" davranışının aynısı.
- Ödül: dik durmak, kolu yukarıda tutmak; ani komut değişimi, tork ve dönme hızı için
  ceza.

```bash
python3 -m venv .venv && .venv/bin/pip install -r sim/requirements.txt          # JAX CUDA 12, NVIDIA GPU
cd sim
../.venv/bin/python train_mjx.py --name v5_closed --steps 25000000              # GTX 1650'de ~38 dk
../.venv/bin/python watch.py --run v5_closed                                    # http://localhost:8765
../.venv/bin/python evaluate.py --run v5_closed --video demo.mp4                # CPU modelinde 100 deneme
../.venv/bin/python stress_test.py runs/v5_closed/params.pkl --tau 0.08 0.12
../.venv/bin/python replay_side.py --up 0 0.98 -0.18 --slew 80                  # gerçek bir yatıştan kalkış
../.venv/bin/python export_policy.py --run v5_closed                            # -> firmware/src/policy_weights.h
g++ -O2 -I../firmware/src -I../firmware/test_host ../firmware/test_host/test_policy.cpp -o /tmp/tp && /tmp/tp
```

Son komut, karttaki sabit noktalı hesaplamanın Python'daki modelle aynı sonucu
verdiğini test eder (tolerans 5e-3).

### Yol boyunca öğrendiklerimiz

- **Robot bir yana düşünce kalkıyor, öbür yanda takılıyorsa** önce servo kablolarına
  bakın. Bizde iki servonun sinyal kablosu pinlerde yer değiştirmişti. Model alttaki
  servoyu sürdüğünü sanırken üsttekini sürüyordu. Kalibrasyondaki eğme testi bunu
  doğrudan gösteriyor.
- **IMU klonları:** İlk sensör WHO_AM_I 0x70 ile cevap veriyordu ve X'te +0,11 g
  sapmıştı. İkincisi 0x68 ile cevap veriyor ve Z'de −0,14 g sapıyor. Düzlük kalibrasyonu
  ikisini de düzeltiyor.
- **Gyro kalibrasyonu robot hareket ederken yapılırsa** robot yerde hareketsiz yatarken
  bile dönüyormuş gibi okur ve kalkmaya hiç başlamaz. Firmware artık ancak robot
  hareketsiz kalınca kalibre ediyor.
- **Sallanma:** İlk model dik dururken alttaki servoyu saniyede 25 kez sağa sola
  sallıyordu. Ani komut değişimine verilen ceza artırılınca bu kayboldu. Firmware'deki
  son iki komutun ortalaması da bu tür bir salınımı söndürüyor.
- **Simülasyonda NaN:** Açık Euler integratörü ve sert temaslar enerji ekleyip
  simülasyonu patlatıyordu. Çözüm `implicitfast` ve temas zaman sabiti 0,01 s oldu.
- **Model hesabı:** ESP32-C3'te kayan nokta birimi yok; float ile bir adım 10 ms
  sürüyordu. Sabit noktalı sürümle yaklaşık 1 ms'ye indi (80 MHz'de 2 ms). Girdiler
  Q9, ara katmanlar Q12.

### Lisans ve kaynak

Mekanik tasarım, StackForce'un **SelfRising 90S** tasarımından
(<https://github.com/Deng-ge-open-source/RL_SelfRisingRobot_StackForce>) türetildi. O
tasarım da HomeMadeGarbage'ın SelfRisingRobot'una dayanıyor. StackForce parçaları
GPL-3.0-only lisanslı (`cad/stackforce/COPYING`) ve SelfStanding v3 parçaları onlardan
türetildi. Bu yüzden deponun tamamı (CAD, simülasyon, firmware) **GPL-3.0-only**
lisanslı; bkz. [`LICENSE`](LICENSE).

Simülasyondaki servo gövdesi modelleri (`cad/stackforce/servo_ref/`,
`sim/meshes/servo_*.stl`) StackForce'un montaj dosyasından alındı. StackForce bu satın
alınmış servo modellerinin kendi kaynak bilgilerini koruduğunu belirtiyor; kaynağı
orada da adıyla verilmiyor.

---

## English

A small two-servo robot. Knock it over in any direction: it falls, waits half a second,
and gets back up using its arm. The rising move was not programmed by hand. A neural
network learned it with PPO in a MuJoCo simulation (MJX on the GPU), and the same network
runs on an ESP32-C3 at 50 Hz in fixed-point arithmetic (10 → 64 → 64 → 2, about 2 ms
per step).

Model details (observation, reward, training, results, fixed-point inference on the
board): [docs/MODEL.md](docs/MODEL.md).

### Team

| Person | Contribution |
|---|---|
| **Emre** ([@EmreUnsalll](https://github.com/EmreUnsalll)) | Mechanical design: the "SelfStanding v3" parts (80 × 80 mm base, electronics tray, longer upper link) |
| **Alihan** ([@HiddeNoob](https://github.com/HiddeNoob)) | Almost all of the circuit (design and build), software |
| **Ege** ([@bitkicayi](https://github.com/bitkicayi)) | Software, assembly, soldering |

### Folders

```
cad/selfstanding_v3/  current parts (STL + SolidWorks SLDPRT); the closed upper link: STL + STEP,
                      made by upper_link_panel.py
cad/stackforce/       starting point: StackForce "SelfRising 90S" (unmodified, GPL-3.0-only)
sim/                  MuJoCo model, CPU and GPU (MJX) environments, training, tests, export
sim/runs/v5_closed/   the trained policy that runs on the board (params.pkl)
firmware/             PlatformIO project for the ESP32-C3
docs/                 photos and video
tools/serial_bridge.py  keeps the serial port open (logging + sending commands)
```

### Hardware

<p align="center">
  <img src="docs/robot-front.jpeg" width="260" alt="Front">
  <img src="docs/robot-side.jpeg" width="260" alt="Side">
</p>

| Part | Note |
|---|---|
| 2 × MG90S servo | J1 = lower servo, J2 = upper servo |
| MPU6050 (GY-521) | flat on top of the base plate |
| ESP32-C3 SuperMini | |
| TP4056 (USB-C) | LiPo charger |
| MT3608 | 3.7 V → 5 V boost converter (see the power note below) |
| 1S LiPo | |
| 330 µF + 470 µF capacitors | between 5 V and GND, close to the servos |

Total mass with the battery: **129.4 g**.

#### Wiring

| From | To (ESP32-C3) |
|---|---|
| MPU6050 VCC / GND | 3V3 / GND |
| MPU6050 SDA / SCL | GPIO6 / GPIO7 |
| Lower servo (J1) signal | **GPIO4** |
| Upper servo (J2) signal | **GPIO3** |
| Servo plus / minus | MT3608 output 5 V / GND |
| ESP32-C3 5V / GND | MT3608 output 5 V / GND |

Power path: LiPo → TP4056 → MT3608 (5 V) → servos and ESP32-C3.

**Power note:** while rising, the two MG90S draw 1–1.5 A for about 0.3–0.5 s. The MT3608
delivers about 0.6–0.8 A in practice, so the voltage sags during the rise. The robot
still works, but the move can lag. The firmware softens this: the two servos never start
moving in the same instant, servo speed is limited and the CPU runs at 80 MHz. The real
fix is a boost converter rated for 2–3 A, or powering the servos straight from the LiPo.

### Firmware

PlatformIO, `espressif32@6.10.0` (plain `espressif32` pulls a broken pioarduino release
on this machine).

```bash
cd firmware
pio run -t upload
```

At power-on the robot:
1. Waits until it is put down and still, then calibrates the gyro. Switching it on in
   your hand is fine: it calibrates once you let go.
2. Centres the servos (the second one 25 ms after the first) and starts on its own. On
   battery it needs no computer and no command.
3. Runs the **STAND → FALL → RISE** cycle:
   - **STAND:** the links are held upright, the policy does not run.
   - Tilted past 45°, it goes to **FALL**: the links stay put and the robot falls.
   - After 0.5 s lying still, it goes to **RISE**: the policy runs and the robot gets up.
   - After 1 s upright, back to **STAND**.

Thresholds and times are in `firmware/src/config.h`.

#### Serial menu (115200)

| Key | Action |
|---|---|
| `?` | help: the command list and the current state (mode, speed limit, calibration values) |
| `r` | stop / start the automatic mode |
| `n` | servos to neutral (stops the automatic mode) |
| `o` | servos off |
| `a` / `z` | J1 ±10° |
| `s` / `x` | J2 ±10° |
| `+` / `-` | servo speed limit ×1.25 / ×0.8 (saved). Default 80°/s gives a calm rise of about 1 s that looks good in a demo. In simulation it gets up from every side down to 60°/s; at 40°/s it sometimes fails. |
| `c` | gyro calibration (robot still) |
| `L` | level calibration, two steps (below) |
| `K` | clear the level calibration |
| `i` | IMU telemetry |
| `t` | policy telemetry (mode, up vector, actions, inference time) |
| `h` | raw MPU6050 data: the accel, temperature and gyro registers as read (int16), with their g / °C / °/s values; sensor axes, no calibration |

Opening the USB port resets the board. To log and send commands, use the serial bridge:

```bash
python tools/serial_bridge.py --log serial.log --fifo serial.cmd
echo -n t > serial.cmd
```

#### Calibration

On a new robot, or after changing the IMU, a servo or the wiring, in this order:

1. **Servo zero:** with the links off, send `n`, then fit the links exactly upright. Fix
   the small remaining offset with `SERVO_CENTER_US`.
2. **Which pin drives which servo:** `a` must turn the lower servo and `s` the upper one.
   If not, swap `PIN_SERVO1` and `PIN_SERVO2`.
3. **Servo directions and IMU axes (tilt test):** with `i` on, send `a` ×3. Tilt the robot
   45° towards the side the middle link leans to: the **+Y** part of the up vector must
   grow. Send `n`, then `s` ×3. Tilt the robot towards the side the upper link leans to:
   **X** must go **negative**. This test does not need you to know which side is "+".
   If it fails, fix `SERVO_DIR`, `IMU_AXIS` and `IMU_SIGN`.
4. **Level:** stand the robot on a flat surface, send `K`, then `L`. Turn it 180° on the
   spot and send `L` again. This measures the sensor's X/Y tilt and Z offset (−0.14 g on
   our MPU6050) and saves them.

### Simulation and training

`sim/robot.xml` is built from the `cad/selfstanding_v3` parts (`sim/prepare_meshes.py`).
The joint axes were measured on the StackForce assembly; the servo bracket did not
change, so they still hold. The simulation models:

- **Servo:** P control, torque limit, torque-speed curve, dead band, 0–24 ms latency,
  horn misalignment.
- **MPU6050:** noise, gyro bias, 44 Hz filter, mounting tilt.
- **Mahony filter:** the same code as the firmware.
- **Randomisation:** masses −15 %/+20 %, base centre of mass ±4 mm, friction 0.4–1.2,
  servo torque 0.06–0.18 N·m, joint damping and friction ×0.5–2.
- **Pushes:** random knocks in the middle of an episode.
- For the first 0.8 s of every episode the servos hold neutral and the policy does not
  act, the same "fall, lie still, then rise" behaviour as the firmware.
- Reward: standing upright with the arm up; penalties for sudden action changes, torque
  and spinning.

```bash
python3 -m venv .venv && .venv/bin/pip install -r sim/requirements.txt          # JAX CUDA 12, NVIDIA GPU
cd sim
../.venv/bin/python train_mjx.py --name v5_closed --steps 25000000              # ~38 min on a GTX 1650
../.venv/bin/python watch.py --run v5_closed                                    # http://localhost:8765
../.venv/bin/python evaluate.py --run v5_closed --video demo.mp4                # 100 runs on the CPU model
../.venv/bin/python stress_test.py runs/v5_closed/params.pkl --tau 0.08 0.12
../.venv/bin/python replay_side.py --up 0 0.98 -0.18 --slew 80                  # rise from a real lying pose
../.venv/bin/python export_policy.py --run v5_closed                            # -> firmware/src/policy_weights.h
g++ -O2 -I../firmware/src -I../firmware/test_host ../firmware/test_host/test_policy.cpp -o /tmp/tp && /tmp/tp
```

The last command checks that the board's fixed-point maths gives the same result as the
Python policy (tolerance 5e-3).

### What we learned along the way

- **If it gets up from one side but gets stuck on the other,** check the servo wires
  first. Our two servo signal wires were swapped on the pins: the policy drove the upper
  servo while it meant the lower one. The tilt test in the calibration shows this
  directly.
- **IMU clones:** the first sensor answered WHO_AM_I 0x70 and was off by +0.11 g in X. The
  second answers 0x68 and is off by −0.14 g in Z. The level calibration fixes both.
- **A gyro calibration taken while the robot moves** makes it read a spin even when it
  lies still, and it never starts to rise. The firmware now calibrates only once the
  robot is still.
- **Dithering:** the first policy shook the lower servo back and forth 25 times a second
  while standing. A larger penalty on sudden action changes removed it. The firmware also
  averages the last two actions, which cancels that kind of oscillation.
- **NaN in simulation:** explicit Euler with stiff contacts added energy and blew the
  simulation up. `implicitfast` and a 0.01 s contact time constant fixed it.
- **Inference:** the ESP32-C3 has no floating-point unit; a float forward pass took 10 ms.
  The fixed-point version takes about 1 ms (2 ms at 80 MHz). Inputs are Q9, hidden layers
  Q12.

### Licence and origin

The mechanical design is derived from StackForce's **SelfRising 90S**
(<https://github.com/Deng-ge-open-source/RL_SelfRisingRobot_StackForce>), which is based
on HomeMadeGarbage's SelfRisingRobot. The StackForce parts are GPL-3.0-only
(`cad/stackforce/COPYING`) and the SelfStanding v3 parts are derived from them, so the
whole repository (CAD, simulation, firmware) is **GPL-3.0-only**; see
[`LICENSE`](LICENSE).

The servo body models used in the simulation (`cad/stackforce/servo_ref/`,
`sim/meshes/servo_*.stl`) come from StackForce's assembly file. StackForce states that
this purchased servo geometry keeps its original provenance, which it does not name.
