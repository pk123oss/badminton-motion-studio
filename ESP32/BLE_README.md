# ESP32-C3 + MPU6050 BLE verification

The USB sketch remains in `mpu6050_usb/`. The BLE sketch is
`mpu6050_ble/mpu6050_ble.ino`. It uses the same configured SDA/SCL GPIOs
(defaults 4/5); confirm they match the working hardware before upload.
Arduino ESP32 3.3.12 supplies BLE. The project-local I2Cdev and MPU6050
libraries are also required.

1. Select the actual ESP32-C3 board and current USB port in Arduino IDE.
   Compile and upload the BLE sketch.
2. At 115200 baud, expect `MPU6050_OK` then
   `BLE advertising: Badminton-IMU-01`. If the sensor check fails, BLE will
   deliberately not advertise; diagnose I2C before continuing.
3. Install the receiver dependency into the existing project environment:

   ```powershell
   .\.venv-python\Scripts\python.exe -m pip install bleak -i https://pypi.tuna.tsinghua.edu.cn/simple
   .\.venv-python\Scripts\python.exe ESP32\ble_receive.py
   ```

The receiver scans for 10 seconds, subscribes for 15 seconds, prints samples
and sequence gaps, then exits. Windows Bluetooth pairing is not required.

Device name: `Badminton-IMU-01` (unit one).
Service UUID: `e3180c11-41ae-4c18-8ec5-522e6c753ef7`.
Notify characteristic UUID: `e3180c12-41ae-4c18-8ec5-522e6c753ef7`.
Notifications are exactly 20 bytes, little-endian `<BBHI6h>`. They carry version `1` or `2`,
flags `0`, sequence (u16), device millis (u32), raw ax,ay,az,gx,gy,gz
(six signed 16-bit values). Values are unscaled register readings, not SI
units. Both the Python bridge and the browser select scales by protocol.

| Protocol | Acceleration | Angular velocity | Target |
| --- | --- | --- | --- |
| 1 | ±2 g, 16384 LSB/g | ±250 °/s, 131 LSB/(°/s) | 50 Hz |
| 2 | ±16 g, 2048 LSB/g | ±2000 °/s, 16.4 LSB/(°/s) | 100 Hz |

The sketch defaults to protocol 2. It verifies the range registers before advertising and sends the original six readings. After connecting, place the racket on a stable surface for one second and use the software tare. The recorded raw counts retain the original bias. Confirm a norm near 1 g and near zero rotation, then check the observed rate and sequence gaps on the intended computer. High-speed swings may still exceed the range.

Set `PROTOCOL` to 1 before compiling to reproduce the earlier 50 Hz configuration. Keep the board still at boot for its 200-sample gyro calibration. The v1 firmware removes this startup bias before transmission. Older hardware works without flashing. Switching ranges cannot recover peaks clipped in older files.

The scale factors follow the [MPU-6050 product specification, sections 6.1 and 6.2](https://cdn.sparkfun.com/assets/a/4/6/8/e/MPU_6050.pdf).
