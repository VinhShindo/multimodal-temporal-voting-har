#ifndef IMU_SENSOR_H
#define IMU_SENSOR_H

#include <Arduino.h>
#include <Wire.h>
// Đọc QMI8658 trực tiếp qua I2C (không dùng library)

// ==================== CONFIG ====================
// Bộ lọc dưới đây CHỈ dùng cho hiển thị/UI (get_filtered_data).
// DỮ LIỆU THU DATASET LÀ RAW (get_raw_data) — không lọc, không deadzone.
static const float ALPHA_ACCEL     = 0.05f;
static const float ALPHA_GYRO      = 0.02f;
static const float ACCEL_DEADZONE  = 50.0f;
static const float GYRO_DEADZONE   = 30.0f;

// Phạm vi cảm biến (khớp với CTRL2/CTRL3 bên dưới) — báo cáo trong /status
static constexpr int IMU_ACCEL_RANGE_G   = 4;
static constexpr int IMU_GYRO_RANGE_DPS  = 512;

// ★ DRDY check: MẶC ĐỊNH TẮT vì STATUS_INT của QMI8658 không đáng tin cậy
// trên nhiều module. Bật = 1 nếu bạn đã cấu hình CTRL8 và xác nhận 0x2D trả 0x03.
#ifndef USE_DRDY_CHECK
#define USE_DRDY_CHECK 0
#endif

// ==================== QMI8658 I2C ====================
static uint8_t g_qmiAddr = 0x6B;

// ==================== STATE ====================
static float rawAccX = 0, rawAccY = 0, rawAccZ = 0;     // mg
static float rawGyroX = 0, rawGyroY = 0, rawGyroZ = 0;  // mdps
static float filtAccX = 0, filtAccY = 0, filtAccZ = 0;
static float filtGyroX = 0, filtGyroY = 0, filtGyroZ = 0;
static float offsetAccX = 0, offsetAccY = 0;
static float offsetGyroX = 0, offsetGyroY = 0, offsetGyroZ = 0;
static bool  isCalibrated = false;
static bool  serialLogEnabled = false;
static volatile uint32_t g_imuReadFail = 0;   // số lần đọc I2C thất bại

// ==================== CALIB STATE ====================
enum CalibState { CALIB_IDLE = 0, CALIB_COLLECTING, CALIB_DONE, CALIB_FAILED };
static CalibState calibState       = CALIB_IDLE;
static uint32_t   calibLastSampleMs = 0;
static int        calibSampleCount  = 0;
static int        calibValidSamples = 0;
static float      calibSumAccX = 0, calibSumAccY = 0;
static float      calibSumGyroX = 0, calibSumGyroY = 0, calibSumGyroZ = 0;
static const int      CALIB_TOTAL_SAMPLES      = 200;
static const uint32_t CALIB_SAMPLE_INTERVAL_MS = 10;
static const uint32_t CALIB_FAIL_RETRY_MS      = 5000;
static uint32_t calibFailedAtMs = 0;

// ==================== REGISTER R/W ====================
static inline void qmi_write_reg(uint8_t reg, uint8_t val) {
  Wire.beginTransmission(g_qmiAddr);
  Wire.write(reg);
  Wire.write(val);
  Wire.endTransmission();
}

static inline uint8_t qmi_read_reg(uint8_t reg) {
  Wire.beginTransmission(g_qmiAddr);
  Wire.write(reg);
  if (Wire.endTransmission(false) != 0) return 0xFF;
  if (Wire.requestFrom(g_qmiAddr, (uint8_t)1) != 1) return 0xFF;
  return Wire.read();
}

// Đọc burst 12 byte từ 0x35 (AX_L ... GZ_H). accel: mg, gyro: mdps
static inline bool qmi_read_raw_i2c(float &ax_mg, float &ay_mg, float &az_mg,
                                     float &gx_mdps, float &gy_mdps, float &gz_mdps) {
  Wire.beginTransmission(g_qmiAddr);
  Wire.write(0x35);
  if (Wire.endTransmission(false) != 0) return false;
  if (Wire.requestFrom(g_qmiAddr, (uint8_t)12) != 12) return false;

  uint8_t buf[12];
  for (int i = 0; i < 12; i++) buf[i] = Wire.read();

  int16_t rax = (int16_t)((buf[1]  << 8) | buf[0]);
  int16_t ray = (int16_t)((buf[3]  << 8) | buf[2]);
  int16_t raz = (int16_t)((buf[5]  << 8) | buf[4]);
  int16_t rgx = (int16_t)((buf[7]  << 8) | buf[6]);
  int16_t rgy = (int16_t)((buf[9]  << 8) | buf[8]);
  int16_t rgz = (int16_t)((buf[11] << 8) | buf[10]);

  ax_mg = rax * 0.122f;
  ay_mg = ray * 0.122f;
  az_mg = raz * 0.122f;
  gx_mdps = rgx * 15.625f;
  gy_mdps = rgy * 15.625f;
  gz_mdps = rgz * 15.625f;
  return true;
}

// ==================== HELPERS ====================
static inline float lowPassFilter(float newVal, float prevVal,
                                  float alpha, float deadzone) {
  float diff = newVal - prevVal;
  if (fabsf(diff) < deadzone) return prevVal;
  return alpha * newVal + (1.0f - alpha) * prevVal;
}

static inline void calculateAngles(float ax, float ay, float az,
                                   float &pitch, float &roll) {
  pitch = atan2(-ax, sqrt(ay * ay + az * az)) * 180.0f / PI;
  roll  = atan2(ay, az) * 180.0f / PI;
}

// ★ DỮ LIỆU THU: RAW, đúng trục cảm biến (không đảo dấu, không lọc, không trừ offset)
inline void get_raw_data(float &ax, float &ay, float &az,
                         float &gx, float &gy, float &gz) {
  const float GRAVITY = 9.80665f;
  ax = rawAccX / 1000.0f * GRAVITY;
  ay = rawAccY / 1000.0f * GRAVITY;
  az = rawAccZ / 1000.0f * GRAVITY;
  gx = rawGyroX / 1000.0f;
  gy = rawGyroY / 1000.0f;
  gz = rawGyroZ / 1000.0f;
}

// Dữ liệu đã lọc — chỉ để hiển thị, KHÔNG dùng để ghi dataset
static inline void get_filtered_data(float &ax, float &ay, float &az,
                                     float &gx, float &gy, float &gz) {
  float accX_mg = filtAccX, accY_mg = filtAccY;
  float gyroX_mdps = filtGyroX, gyroY_mdps = filtGyroY, gyroZ_mdps = filtGyroZ;
  if (isCalibrated) {
    accX_mg -= offsetAccX;  accY_mg -= offsetAccY;
    gyroX_mdps -= offsetGyroX; gyroY_mdps -= offsetGyroY; gyroZ_mdps -= offsetGyroZ;
  }
  const float GRAVITY = 9.80665f;
  ax = accX_mg / 1000.0f * GRAVITY;
  ay = accY_mg / 1000.0f * GRAVITY;
  az = (-filtAccZ) / 1000.0f * GRAVITY;
  gx = gyroX_mdps / 1000.0f;
  gy = gyroY_mdps / 1000.0f;
  gz = gyroZ_mdps / 1000.0f;
}

inline void setSerialLogging(bool enable) { serialLogEnabled = enable; }

// ==================== CALIBRATION ====================
// Offset chỉ được BÁO CÁO (metadata) để hậu xử lý; KHÔNG trừ vào dữ liệu raw.
inline void calibrate_start() {
  calibState        = CALIB_COLLECTING;
  calibLastSampleMs = millis();
  calibSampleCount  = 0;
  calibValidSamples = 0;
  calibSumAccX = calibSumAccY = 0.0f;
  calibSumGyroX = calibSumGyroY = calibSumGyroZ = 0.0f;
  Serial.println("[Calib] Bắt đầu... Giữ yên đồng hồ!");
}

inline bool calibrate_tick() {
  if (calibState == CALIB_FAILED) {
    if (millis() - calibFailedAtMs >= CALIB_FAIL_RETRY_MS) calibrate_start();
    return false;
  }
  if (calibState != CALIB_COLLECTING) return false;

  uint32_t now = millis();
  if (now - calibLastSampleMs < CALIB_SAMPLE_INTERVAL_MS) return false;
  calibLastSampleMs = now;

  float ax, ay, az, gx, gy, gz;
  if (qmi_read_raw_i2c(ax, ay, az, gx, gy, gz)) {
    calibSumAccX  += ax;  calibSumAccY  += ay;
    calibSumGyroX += gx;  calibSumGyroY += gy;  calibSumGyroZ += gz;
    calibValidSamples++;
  }
  calibSampleCount++;

  if (calibSampleCount >= CALIB_TOTAL_SAMPLES) {
    if (calibValidSamples == 0) {
      Serial.println("[Calib] Thất bại!");
      isCalibrated    = false;
      calibState      = CALIB_FAILED;
      calibFailedAtMs = now;
      return false;
    }
    offsetAccX  = calibSumAccX  / calibValidSamples;
    offsetAccY  = calibSumAccY  / calibValidSamples;
    offsetGyroX = calibSumGyroX / calibValidSamples;
    offsetGyroY = calibSumGyroY / calibValidSamples;
    offsetGyroZ = calibSumGyroZ / calibValidSamples;
    isCalibrated = true;
    calibState   = CALIB_DONE;
    Serial.printf("[Calib] Hoàn tất! offset_ax=%.1f mg, offset_gx=%.1f mdps\n",
                  offsetAccX, offsetGyroX);
    return true;
  }
  return false;
}

inline bool imu_is_calibrated()     { return isCalibrated; }
inline bool imu_calibrate_running() { return calibState == CALIB_COLLECTING; }

// ==================== INIT ====================
inline bool imu_init() {
  Wire.begin(6, 7);
  Wire.setClock(400000);
  delay(20);

  uint8_t addrs[] = {0x6B, 0x6A};
  bool found = false;
  for (int i = 0; i < 2; i++) {
    g_qmiAddr = addrs[i];
    Wire.beginTransmission(g_qmiAddr);
    if (Wire.endTransmission() == 0) {
      uint8_t who = qmi_read_reg(0x00);
      Serial.printf("[QMI8658] @ 0x%02X, WHO_AM_I=0x%02X\n", g_qmiAddr, who);
      if (who == 0x05) { found = true; break; }
    }
  }
  if (!found) {
    Serial.println("LỖI: Không tìm thấy QMI8658!");
    isCalibrated = false;
    return false;
  }

  qmi_write_reg(0x60, 0xB0);   // soft reset
  delay(50);

  // ★ FIX: enable register là CTRL7 (0x08), KHÔNG phải CTRL5 (0x06)
  qmi_write_reg(0x08, 0x00);   // CTRL7: disable trước khi config
  delay(5);
  qmi_write_reg(0x02, 0x40);   // CTRL1: auto-increment
  qmi_write_reg(0x03, 0x13);   // CTRL2: Accel ±4g, ODR (theo datasheet 0x13)
  qmi_write_reg(0x04, 0x53);   // CTRL3: Gyro ±512dps, ODR (theo datasheet 0x53)
  delay(5);
  qmi_write_reg(0x08, 0x03);   // CTRL7: aEN=1, gEN=1 → enable cả 2
  delay(100);

  uint8_t v1 = qmi_read_reg(0x02), v2 = qmi_read_reg(0x03);
  uint8_t v3 = qmi_read_reg(0x04), v7 = qmi_read_reg(0x08);
  Serial.printf("[QMI8658] CTRL1=0x%02X CTRL2=0x%02X CTRL3=0x%02X CTRL7=0x%02X (expect 40 13 53 03)\n",
                v1, v2, v3, v7);
  if (v2 != 0x13 || v3 != 0x53 || v7 != 0x03) {
    Serial.println("[QMI8658] ⚠️ Register không ghi đúng!");
  }

  // ★ Diagnostic STATUSINT: cho biết DRDY có dùng được không
  //   Nếu luôn 0x00 → module không update STATUS_INT → DRDY không dùng được
  for (int i = 0; i < 3; i++) {
    uint8_t s = qmi_read_reg(0x2D);
    Serial.printf("[QMI8658] STATUSINT[%d]=0x%02X (sda=%d gda=%d)\n",
                  i, s, s & 1, (s >> 1) & 1);
    delay(10);
  }

  // Đọc raw để xác nhận sensor sống
  {
    float ax, ay, az, gx, gy, gz;
    if (qmi_read_raw_i2c(ax, ay, az, gx, gy, gz)) {
      Serial.printf("[QMI8658] First raw: a=(%.1f, %.1f, %.1f)mg  g=(%.1f, %.1f, %.1f)mdps\n",
                    ax, ay, az, gx, gy, gz);
      if (ax == 0 && ay == 0 && az == 0 && gx == 0 && gy == 0 && gz == 0) {
        Serial.println("[QMI8658] ⚠️ Raw = 0! Sensor chưa enable hoặc config sai.");
      }
    } else {
      Serial.println("[QMI8658] ⚠️ Không đọc được raw!");
    }
  }

  calibrate_start();
  return true;
}

// ==================== UPDATE ====================
// DRDY check: chỉ đọc STATUS_INT nếu USE_DRDY_CHECK = 1 (mặc định tắt).
static inline bool qmi_data_ready() {
  Wire.beginTransmission(g_qmiAddr);
  Wire.write(0x2D);
  if (Wire.endTransmission(false) != 0) return false;
  if (Wire.requestFrom(g_qmiAddr, (uint8_t)1) != 1) return false;
  uint8_t s = Wire.read();
  return (s & 0x03) == 0x03;
}

inline bool imu_update() {
#if USE_DRDY_CHECK
  if (!qmi_data_ready()) return true;
#endif

  float ax, ay, az, gx, gy, gz;
  if (!qmi_read_raw_i2c(ax, ay, az, gx, gy, gz)) {
    g_imuReadFail++;
    return false;
  }

  // ★ Sanity check: loại bỏ mẫu bị hỏng rõ ràng (bus glitch, byte shift cực đại).
  //   Giới hạn đọc: accel ±4g → max 4000mg; gyro ±512dps → max 512000mdps.
  //   Dùng ngưỡng rộng hơn 1 bậc để không loại nhầm dao động mạnh.
  if (fabsf(ax) > 6000.0f || fabsf(ay) > 6000.0f || fabsf(az) > 6000.0f ||
      fabsf(gx) > 600000.0f || fabsf(gy) > 600000.0f || fabsf(gz) > 600000.0f) {
    g_imuReadFail++;
    return false;   // giữ giá trị trước
  }

  rawAccX = ax; rawAccY = ay; rawAccZ = az;
  rawGyroX = gx; rawGyroY = gy; rawGyroZ = gz;

  filtAccX  = lowPassFilter(ax, filtAccX, ALPHA_ACCEL, ACCEL_DEADZONE);
  filtAccY  = lowPassFilter(ay, filtAccY, ALPHA_ACCEL, ACCEL_DEADZONE);
  filtAccZ  = lowPassFilter(az, filtAccZ, ALPHA_ACCEL, ACCEL_DEADZONE);
  filtGyroX = lowPassFilter(gx, filtGyroX, ALPHA_GYRO,  GYRO_DEADZONE);
  filtGyroY = lowPassFilter(gy, filtGyroY, ALPHA_GYRO,  GYRO_DEADZONE);
  filtGyroZ = lowPassFilter(gz, filtGyroZ, ALPHA_GYRO,  GYRO_DEADZONE);
  return true;
}

#endif