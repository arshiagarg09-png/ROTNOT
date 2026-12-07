# RotNot

**A Multimodal Edge-AI Box for Food-Type Recognition and Four-Stage Freshness Grading of Fruits and Vegetables**

Capstone project CPG 229, Computer Science and Engineering Department, Thapar Institute of Engineering and Technology, Patiala (December 2026).

RotNot is a closed box that photographs the produce placed inside it, measures the methane it gives off, and tells the user on a phone what the item is and how fresh it is: **Fresh, Aging, Spoiling soon or Rotten**. It works for six foods: banana, carrot, guava, Indian gooseberry, mango and tomato.

## How it works

1. A Logitech Brio 105 USB camera photographs the item every 3 seconds.
2. The box checks if it is empty by comparing the frame with a saved empty-box photo.
3. An EfficientNet-B0 network with two heads (6 foods, 4 stages) runs on the Jetson Nano through ONNX Runtime.
4. If the food confidence is below 0.60, the box reports **Unknown item**.
5. For banana, carrot and mango, an MQ-4 methane reading (through an ADS1115 ADC) confirms the grade, or raises it when the item looks fresh but already smells spoiled. For guava, gooseberry and tomato the camera is used alone, because methane did not separate fresh from spoiled for them in the data.
6. The last 5 results are smoothed, then published as JSON, a live web page and a CSV log on port 8080.
7. The Flutter app polls the box over Wi-Fi, shows the result and alerts, and stores items per user in Firebase.

## Results (1,479 photos from 33 held-out days)

| Metric | RGB model |
|---|---|
| Food identification | 100 % |
| Freshness stage (ONNX model on the box) | 86.3 % (best PyTorch checkpoint 87.0 %) |
| Within one stage | 100 % |
| Macro-F1 / quadratic weighted kappa | 0.855 / 0.947 |
| Inference time (laptop CPU) | 15.6 ms per image |

Stage accuracy per food: banana 100 %, carrot 100 %, guava 99.3 %, gooseberry 90.7 %, tomato 82.7 %, mango 51.8 %. The report (Section 5.5.6) explains why mango is low: stages are labelled by day rather than by appearance, mango spoils inside before its skin changes, it had only 8 recording days, and the classes are imbalanced.

## Repository layout

| Folder | Contents |
|---|---|
| `device/` | What runs on the Jetson Nano: `src/rotnot_device.py`, `src/rotnot_pipeline.py`, `models/rotnot_rgb.onnx`, `models/gas_thresholds.json`, `rotnot.service`, `install_autostart.sh`, 24 test photos, `JETSON_SETUP.md` |
| `training/` | Training and evaluation: `make_labels.py`, `prep_cache.py`, `train.py`, `gas_thresholds.py`, `test_images.py`, `live_demo.py`; trained models (`.pt` and `.onnx`, RGB and IR), evaluation reports, held-out day lists, training logs, `labels.csv` |
| `app/` | Flutter mobile app (Firebase sign-in, Cloud Firestore, live result card, alerts, analytics). `app/firmware/` has the ESP32-S3 demo telemetry firmware and a Jetson telemetry server |
| `release/` | Built Android app `RotNot-app.apk` |
| `docs/` | Capstone report (PDF, Word, LaTeX with figures), submitted final report, presentation, video script |
| `data/` | How to get the TR-6 dataset (not included, about 21 GB) |

## Hardware and wiring

| Part | Connection |
|---|---|
| NVIDIA Jetson Nano B01 (P3450), JetPack 4.6, Python 3.6 | 5 V 4 A barrel jack, J48 jumper fitted |
| Logitech Brio 105 | USB, `/dev/video0` |
| ADS1115 16-bit ADC | VDD pin 1 (3.3 V), SDA pin 3, SCL pin 5 (I2C bus 1), ADDR to GND (0x48) |
| MQ-4 methane sensor | VCC pin 2 (5 V), AO to ADS1115 **A1** (used) |
| MQ-3 alcohol sensor | VCC pin 2 (5 V), AO to ADS1115 A0 (installed, not used) |
| MPU6050 | Same I2C bus, 0x68 (installed, not used) |
| Waveshare IMX219-77IR | CSI connector (not detected, error -121) |
| TP-Link USB Wi-Fi | USB |
| All grounds | pin 6 |

Check: `i2cdetect -y -r 1` shows 48 and 68; `v4l2-ctl --list-devices` shows the Brio at `/dev/video0`.

## Run it on the Jetson

```bash
# 1. copy the device folder to the Jetson
scp -r device drivesafeai@<box-ip>:~/rotnot
ssh drivesafeai@<box-ip>
cd ~/rotnot
pip3 install onnxruntime smbus2          # OpenCV and NumPy come with JetPack

# 2. one-time setup, box empty and closed, MQ-4 warmed up for 30 minutes
python3 src/rotnot_device.py --capture-empty
python3 src/rotnot_device.py --calibrate --channel 1

# 3. start automatically at every boot
bash install_autostart.sh
```

Open `http://<box-ip>:8080/` in a browser, or enter the box IP in the app.

| Task | Command |
|---|---|
| Start / stop / restart | `sudo systemctl start rotnot` / `stop` / `restart` |
| Status | `systemctl status rotnot` |
| Live log | `journalctl -u rotnot -f` |
| Turn off auto-start | `sudo systemctl disable rotnot` |
| Safe shutdown | `sudo shutdown now` |
| Test without camera or sensor | `python3 src/rotnot_device.py --image test_photos/Banana_Rotten.jpg --fake-methane 20` |

HTTP routes: `/` (live page), `/api/telemetry` (JSON), `/api/telemetry.csv`, `/api/snapshot.jpg`.

### Troubleshooting

| Problem | Fix |
|---|---|
| Page or app does not open | Same Wi-Fi? Check `hostname -I`, `systemctl status rotnot`, port 8080 |
| Camera not ready | Replug the Brio, check `v4l2-ctl --list-devices`, restart the service |
| Always "Box is empty", or never | Box moved or lighting changed: run `--capture-empty` again |
| Always "Unknown item" | Use one of the 6 foods, centre it, close the lid, LEDs on |
| "MQ-4 not calibrated yet" | Warm up 30 min, run `--calibrate --channel 1` |
| `i2cdetect` does not show 48 | Reseat the wires on pins 1, 3, 5 |

## Train the model again

```bash
cd training
pip install torch torchvision timm onnx onnxruntime scikit-learn opencv-python matplotlib
python src/make_labels.py        # TR-6 -> labels.csv with 4 stages
python src/prep_cache.py         # resized image cache
python src/train.py              # EfficientNet-B0, 2 heads, 12 epochs, exports ONNX
python src/gas_thresholds.py     # per-food methane limits -> gas_thresholds.json
```

Settings: loss 0.5·CE(food) + CE(stage) with label smoothing 0.1, AdamW (lr 3e-4, weight decay 0.05), OneCycle, batch 64, 224×224, balanced sampler, split by whole days.

## Mobile app

```bash
cd app
flutter pub get
flutter run            # or: flutter build apk --release
```

The ready-made APK is in `release/`.

## Team

| Member | Role |
|---|---|
| Arshia Garg (team leader) | Hardware, sensors and IR integration |
| Harshiya Joshi | Jetson deployment |
| Japneet Kaur | AI model |
| Krishna Mittal | UI/UX and dashboard |
| Tanveer Singh | Mobile app and cloud |

Mentors: Dr. Shailendra Tiwari and Dr. Manju, CSED, TIET Patiala.

## Acknowledgement

Models were trained on the public TR-6 (TriModal Ripeness 6) dataset, Unnikrishnan et al., *Data in Brief*, 2026, doi:10.1016/j.dib.2026.112545.
