#include <Wire.h>
#include <MPU6050.h>
#ifndef I2C_SDA_PIN
#define I2C_SDA_PIN 4
#endif
#ifndef I2C_SCL_PIN
#define I2C_SCL_PIN 5
#endif
MPU6050 imu;
void setup(){Serial.begin(115200);Wire.begin(I2C_SDA_PIN,I2C_SCL_PIN);imu.initialize();Serial.println(imu.testConnection()?"MPU6050_OK":"MPU6050_ERROR");}
void loop(){int16_t ax,ay,az,gx,gy,gz;imu.getMotion6(&ax,&ay,&az,&gx,&gy,&gz);Serial.printf("%lu,%d,%d,%d,%d,%d,%d\n",millis(),ax,ay,az,gx,gy,gz);delay(20);}
