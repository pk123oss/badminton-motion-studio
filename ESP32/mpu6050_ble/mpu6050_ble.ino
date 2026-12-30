#include <Wire.h>
#include <MPU6050.h>
#include <BLEDevice.h>
#include <BLEServer.h>
#include <BLE2902.h>

#define SERVICE_UUID "e3180c11-41ae-4c18-8ec5-522e6c753ef7"
#define DATA_UUID "e3180c12-41ae-4c18-8ec5-522e6c753ef7"
#ifndef I2C_SDA_PIN
#define I2C_SDA_PIN 4
#endif
#ifndef I2C_SCL_PIN
#define I2C_SCL_PIN 5
#endif

MPU6050 imu;
// v2 preserves all six signed readings. Apply a software tare on the host
// after the user places the racket still. Set to 1 for the legacy firmware.
static constexpr uint8_t PROTOCOL = 2;
static_assert(PROTOCOL == 1 || PROTOCOL == 2, "Unsupported racket protocol");
static constexpr uint32_t SAMPLE_MS = PROTOCOL == 2 ? 10 : 20;
BLEServer *server;
BLECharacteristic *dataCharacteristic;
volatile bool connected = false;
bool wasConnected = false;
bool sensorReady = false;
uint16_t sequence = 0;
uint32_t nextSample = 0;
int32_t gyroBiasX = 0;
int32_t gyroBiasY = 0;
int32_t gyroBiasZ = 0;

static const uint16_t CALIBRATION_SAMPLES = 200;
static const uint16_t CALIBRATION_DELAY_MS = 5;

class ConnectionCallbacks : public BLEServerCallbacks {
  void onConnect(BLEServer *) override { connected = true; }
  void onDisconnect(BLEServer *) override { connected = false; }
};

void put16(uint8_t *p, uint16_t value) {
  p[0] = value & 0xff;
  p[1] = value >> 8;
}
void put32(uint8_t *p, uint32_t value) {
  put16(p, value & 0xffff);
  put16(p + 2, value >> 16);
}

void calibrateGyro() {
  int64_t sumX = 0;
  int64_t sumY = 0;
  int64_t sumZ = 0;
  Serial.println("CALIBRATION_START: keep the sensor still");
  delay(300);
  for (uint16_t i = 0; i < CALIBRATION_SAMPLES; ++i) {
    int16_t ax, ay, az, gx, gy, gz;
    imu.getMotion6(&ax, &ay, &az, &gx, &gy, &gz);
    sumX += gx;
    sumY += gy;
    sumZ += gz;
    delay(CALIBRATION_DELAY_MS);
  }
  gyroBiasX = sumX / CALIBRATION_SAMPLES;
  gyroBiasY = sumY / CALIBRATION_SAMPLES;
  gyroBiasZ = sumZ / CALIBRATION_SAMPLES;
  Serial.printf("CALIBRATION_DONE: gyro_bias=%ld,%ld,%ld\n", gyroBiasX, gyroBiasY, gyroBiasZ);
}

void setup() {
  Serial.begin(115200);
  Wire.begin(I2C_SDA_PIN, I2C_SCL_PIN);
  imu.initialize();
  sensorReady = imu.testConnection();
  Serial.println(sensorReady ? "MPU6050_OK" : "MPU6050_ERROR");
  if (!sensorReady) return;
  if (PROTOCOL == 2) {
    imu.setFullScaleAccelRange(MPU6050_ACCEL_FS_16);
    imu.setFullScaleGyroRange(MPU6050_GYRO_FS_2000);
    if (imu.getFullScaleAccelRange() != MPU6050_ACCEL_FS_16 ||
        imu.getFullScaleGyroRange() != MPU6050_GYRO_FS_2000) {
      sensorReady = false;
      Serial.println("MPU6050_RANGE_ERROR");
      return;
    }
    Serial.println("IMU v2: 16g, 2000dps, 100Hz; use host tare");
  } else {
    calibrateGyro();
  }

  // Fixed site identifier for this physical unit. Use -02, -03 for later units.
  BLEDevice::init("Badminton-IMU-01");
  server = BLEDevice::createServer();
  server->setCallbacks(new ConnectionCallbacks());
  BLEService *service = server->createService(SERVICE_UUID);
  dataCharacteristic = service->createCharacteristic(DATA_UUID,
      BLECharacteristic::PROPERTY_READ | BLECharacteristic::PROPERTY_NOTIFY);
  dataCharacteristic->addDescriptor(new BLE2902());
  service->start();
  BLEAdvertising *advertising = BLEDevice::getAdvertising();
  advertising->addServiceUUID(SERVICE_UUID);
  advertising->setScanResponse(true);
  BLEDevice::startAdvertising();
  Serial.println("BLE advertising: Badminton-IMU-01");
}

void loop() {
  if (!sensorReady) { delay(1000); return; }
  if (!connected && wasConnected) {
    delay(200);
    server->startAdvertising();
    Serial.println("BLE advertising restarted");
  }
  wasConnected = connected;
  uint32_t now = millis();
  if ((int32_t)(now - nextSample) < 0) { delay(1); return; }
  nextSample = now + SAMPLE_MS;
  if (!connected) return;

  int16_t ax, ay, az, gx, gy, gz;
  imu.getMotion6(&ax, &ay, &az, &gx, &gy, &gz);
  uint8_t packet[20] = {PROTOCOL, 0};
  put16(packet + 2, sequence++);
  put32(packet + 4, now);
  gx = (int16_t)(gx - gyroBiasX);
  gy = (int16_t)(gy - gyroBiasY);
  gz = (int16_t)(gz - gyroBiasZ);
  const int16_t axes[] = {ax, ay, az, gx, gy, gz};
  for (int i = 0; i < 6; ++i) put16(packet + 8 + i * 2, (uint16_t)axes[i]);
  dataCharacteristic->setValue(packet, sizeof(packet));
  dataCharacteristic->notify();
}
