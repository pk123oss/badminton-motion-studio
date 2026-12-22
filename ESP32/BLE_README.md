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
Notifications are exactly 20 bytes, little-endian `<BBHI6h>`: version `1`,
flags `0`, sequence (u16), device millis (u32), raw ax,ay,az,gx,gy,gz
(six signed 16-bit values). Values are unscaled register readings, not SI
units. Sampling target is 50 Hz, but actual rate/loss must be measured.
Browser capture, video sync, and battery operation are not yet validated.

At every power-up the firmware performs a 200-sample gyro zero calibration
(about 1.3 seconds including settling). Keep the board completely still during
`CALIBRATION_START` and until `CALIBRATION_DONE` appears. The gyro values in
BLE packets have this startup bias removed. Accelerometer values intentionally
retain gravity: a stationary axis aligned with gravity is expected to be near
`+/-16384` at the default +/-2g range, not zero. The calibration is recalculated
on every boot because gyro bias changes with temperature and supply conditions;
it is not permanently written to flash.
