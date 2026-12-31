#ifndef DATA_RECORDER_H
#define DATA_RECORDER_H

#include <Arduino.h>
#include <WiFi.h>
#include <HTTPClient.h>
#include <ArduinoJson.h>
#include <WebServer.h>
#include <freertos/FreeRTOS.h>
#include <freertos/task.h>
#include <freertos/queue.h>
#include <freertos/semphr.h>

#include "imu_sensor.h"
#include "max30102_sensor.h"

#define FW_VERSION "rec-2.1-dataset"

// ==================== CẤU HÌNH ====================
static constexpr uint32_t REC_SAMPLE_INTERVAL_MS = 20;    // 50 Hz
static constexpr int      REC_SAMPLE_RATE_HZ     = 50;
static constexpr int      REC_BATCH_SIZE          = 25;
static constexpr int      REC_QUEUE_LEN           = 1000;
static constexpr uint32_t REC_FLUSH_TIMEOUT_MS    = 1000;
static constexpr uint32_t REC_DIAG_INTERVAL_MS    = 5000;

// ==================== 20 HÀNH ĐỘNG ====================
enum ActionId {
  ACT_STANDING = 0, ACT_SITTING = 1, ACT_LYING = 2, ACT_WALKING = 3,
  ACT_RUNNING = 4, ACT_STANDING_UP = 5, ACT_SITTING_DOWN = 6,
  ACT_JUMPING = 7, ACT_TURNING = 8, ACT_BENDING = 9,
  ACT_WAVING_HAND = 10, ACT_CLAPPING = 11, ACT_POINTING = 12,
  ACT_DRINKING = 13, ACT_USING_PHONE = 14, ACT_PICKING_UP = 15,
  ACT_CARRYING_OBJECT = 16, ACT_CHECKING_TIME = 17, ACT_POCKET_OUT = 18,
  ACT_PUSHING = 19, ACT_NONE = 255,
};

static const char* ACTION_NAMES[] = {
  "standing", "sitting", "lying", "walking", "running",
  "standing_up", "sitting_down", "jumping", "turning", "bending",
  "waving_hand", "clapping", "pointing", "drinking", "using_phone",
  "picking_up", "carrying_object", "checking_time", "pocket_out", "pushing"
};
static constexpr int ACTION_COUNT = 20;

// ==================== SAMPLE ====================
struct RecSample {
  uint32_t seq;
  uint32_t t_ms;
  float    ax, ay, az;
  float    gx, gy, gz;
  float    bpm;
  uint8_t  finger;
  uint8_t  imu_ok;
};

// ==================== STATE ====================
static volatile bool     g_recActive        = false;
static String            g_recSessionId     = "";
static String            g_recBackendUrl    = "";

static volatile uint32_t g_recSeq           = 0;
static volatile uint32_t g_recSamplesTotal  = 0;
static volatile uint32_t g_recBatchesSent   = 0;
static volatile uint32_t g_recBatchesFailed = 0;
static volatile uint32_t g_recDropped       = 0;
static volatile int      g_recCurrentAction = ACT_NONE;

static volatile bool     g_imuReady = false;
static volatile int      g_batteryPercent = -1;

static volatile uint32_t g_diagLoopCount      = 0;
static volatile uint32_t g_diagLastLoopCount  = 0;
static volatile uint32_t g_diagQueueCount     = 0;
static volatile uint32_t g_diagLastQueueCount = 0;
static volatile uint32_t g_diagLastLogMs      = 0;
static volatile uint32_t g_diagMaxBodyUs      = 0;

// ==================== I2C MUTEX ====================
static SemaphoreHandle_t g_wireMutex = nullptr;

inline void wireLock()   { if (g_wireMutex) xSemaphoreTake(g_wireMutex, portMAX_DELAY); }
inline void wireUnlock() { if (g_wireMutex) xSemaphoreGive(g_wireMutex); }

// ==================== RTOS ====================
static QueueHandle_t g_sampleQueue   = nullptr;
static TaskHandle_t  g_samplingTaskH = nullptr;
static TaskHandle_t  g_httpTaskH     = nullptr;

// ==================== SAMPLING TASK (Core 1) ====================
static void samplingTask(void *pv) {
  TickType_t lastWake = xTaskGetTickCount();
  const TickType_t period = pdMS_TO_TICKS(REC_SAMPLE_INTERVAL_MS);
  uint32_t lastImuPrintMs = 0;
  constexpr uint32_t IMU_PRINT_INTERVAL_MS = 500;   // 2 Hz

  while (1) {
    vTaskDelayUntil(&lastWake, period);
    if (!g_imuReady) continue;

    uint32_t t0 = micros();
    uint32_t tSample;
    bool readOk;

    wireLock();
    if (imu_calibrate_running()) calibrate_tick();
    tSample = millis();
    readOk  = imu_update();
    wireUnlock();
    g_diagLoopCount++;

    uint32_t body_us = micros() - t0;
    if (body_us > g_diagMaxBodyUs) g_diagMaxBodyUs = body_us;

    if (tSample - lastImuPrintMs >= IMU_PRINT_INTERVAL_MS) {
      lastImuPrintMs = tSample;
      float ax, ay, az, gx, gy, gz;
      get_raw_data(ax, ay, az, gx, gy, gz);
      // Serial.printf(
      //   "[IMU] raw a=(%7.0f,%7.0f,%7.0f)mg  g=(%7.0f,%7.0f,%7.0f)mdps | "
      //   "conv a=(%6.2f,%6.2f,%6.2f)m/s2  g=(%7.2f,%7.2f,%7.2f)dps | cal=%d ok=%d\n",
      //   rawAccX, rawAccY, rawAccZ,
      //   rawGyroX, rawGyroY, rawGyroZ,
      //   ax, ay, az, gx, gy, gz,
      //   (int)imu_is_calibrated(), (int)readOk);
    }

    if (!g_recActive) continue;

    RecSample s;
    s.seq    = g_recSeq++;
    s.t_ms   = tSample;
    s.imu_ok = readOk ? 1 : 0;
    get_raw_data(s.ax, s.ay, s.az, s.gx, s.gy, s.gz);
    s.bpm    = get_bpm();
    s.finger = is_finger_detected() ? 1 : 0;

    if (xQueueSend(g_sampleQueue, &s, 0) == pdTRUE) {
      g_recSamplesTotal++;
      g_diagQueueCount++;
    } else {
      g_recDropped++;
    }
  }
}

// ==================== HTTP SEND ====================
static bool sendBatchHttp(RecSample *batch, int count) {
  if (count == 0) return true;
  if (WiFi.status() != WL_CONNECTED) return false;
  if (g_recBackendUrl.length() == 0) return false;

  String sid = g_recSessionId;
  DynamicJsonDocument doc(20000);
  doc["session_id"] = sid;
  JsonArray arr = doc.createNestedArray("samples");
  for (int i = 0; i < count; i++) {
    JsonObject o = arr.createNestedObject();
    o["seq"]    = batch[i].seq;
    o["t_ms"]   = batch[i].t_ms;
    o["ax"]     = batch[i].ax;
    o["ay"]     = batch[i].ay;
    o["az"]     = batch[i].az;
    o["gx"]     = batch[i].gx;
    o["gy"]     = batch[i].gy;
    o["gz"]     = batch[i].gz;
    o["bpm"]    = batch[i].bpm;
    o["finger"] = batch[i].finger;
    o["imu_ok"] = batch[i].imu_ok;
  }
  String body;
  serializeJson(doc, body);

  HTTPClient http;
  http.begin(g_recBackendUrl + "/imu_batch");
  http.addHeader("Content-Type", "application/json");
  http.setTimeout(3000);
  int code = http.POST(body);
  http.end();
  return (code >= 200 && code < 300);
}

// ==================== HTTP TASK (Core 0) ====================
static void httpTask(void *pv) {
  RecSample batch[REC_BATCH_SIZE];
  int       batchCount       = 0;
  uint32_t  lastFlushAttempt = millis();

  while (1) {
    if (batchCount < REC_BATCH_SIZE) {
      RecSample s;
      if (xQueueReceive(g_sampleQueue, &s, pdMS_TO_TICKS(20)) == pdPASS) {
        batch[batchCount++] = s;
      }
    } else {
      vTaskDelay(pdMS_TO_TICKS(20));
    }

    bool full     = (batchCount >= REC_BATCH_SIZE);
    bool timedOut = (batchCount > 0) &&
                    ((millis() - lastFlushAttempt) >= REC_FLUSH_TIMEOUT_MS);
    bool stopping = (!g_recActive) && (batchCount > 0) &&
                    (uxQueueMessagesWaiting(g_sampleQueue) == 0);

    if (full || timedOut || stopping) {
      bool ok = sendBatchHttp(batch, batchCount);
      if (ok) {
        g_recBatchesSent++;
        batchCount = 0;
      } else {
        g_recBatchesFailed++;
        vTaskDelay(pdMS_TO_TICKS(stopping ? 300 : 100));
      }
      lastFlushAttempt = millis();
    }
  }
}

// ==================== PUBLIC API ====================
inline void recorder_begin(const String &backendUrl) {
  g_recBackendUrl = backendUrl;
  g_recActive     = false;

  g_wireMutex   = xSemaphoreCreateMutex();
  g_sampleQueue = xQueueCreate(REC_QUEUE_LEN, sizeof(RecSample));
  if (!g_sampleQueue) { Serial.println("[Rec] Queue fail!"); return; }

  xTaskCreatePinnedToCore(samplingTask, "rec_sampling", 4096, nullptr,
                          configMAX_PRIORITIES - 1, &g_samplingTaskH, 1);
  xTaskCreatePinnedToCore(httpTask, "rec_http", 12288, nullptr,
                          1, &g_httpTaskH, 0);

  Serial.printf("[Rec] Tasks started. Backend=%s\n", backendUrl.c_str());
}

inline void recorder_setBackend(const String &url) { g_recBackendUrl = url; }

inline bool recorder_start(const String &sessionId) {
  if (g_recActive) return false;

  RecSample tmp;
  while (xQueueReceive(g_sampleQueue, &tmp, 0) == pdPASS) {}

  g_recSessionId     = sessionId;
  g_recSeq           = 0;
  g_recSamplesTotal  = 0;
  g_recBatchesSent   = 0;
  g_recBatchesFailed = 0;
  g_recDropped       = 0;
  g_recCurrentAction = ACT_NONE;

  g_diagLoopCount = g_diagLastLoopCount = 0;
  g_diagQueueCount = g_diagLastQueueCount = 0;
  g_diagMaxBodyUs = 0;
  g_diagLastLogMs = millis();

  g_recActive = true;
  Serial.printf("[Rec] ▶ START session=%s\n", sessionId.c_str());
  return true;
}

inline void recorder_stop() {
  if (!g_recActive) return;
  g_recActive = false;
  vTaskDelay(pdMS_TO_TICKS(200));
  Serial.printf("[Rec] ■ STOP. samples=%u sent=%u failed=%u dropped=%u\n",
                (unsigned)g_recSamplesTotal, (unsigned)g_recBatchesSent,
                (unsigned)g_recBatchesFailed, (unsigned)g_recDropped);
}

inline void recorder_reset_state() {
  g_recActive        = false;
  g_recSessionId     = "";
  g_recSeq           = 0;
  g_recSamplesTotal  = 0;
  g_recBatchesSent   = 0;
  g_recBatchesFailed = 0;
  g_recDropped       = 0;
  g_recCurrentAction = ACT_NONE;
  RecSample tmp;
  while (xQueueReceive(g_sampleQueue, &tmp, 0) == pdPASS) {}
  Serial.println("[Rec] State reset.");
}

// ==================== DIAGNOSTIC ====================
inline void recorder_diag_tick(uint32_t now) {
  if (now - g_diagLastLogMs < REC_DIAG_INTERVAL_MS) return;
  uint32_t dt_ms = now - g_diagLastLogMs;
  uint32_t loop_now = g_diagLoopCount, queue_now = g_diagQueueCount;
  float loop_hz  = (loop_now  - g_diagLastLoopCount)  * 1000.0f / dt_ms;
  float queue_hz = (queue_now - g_diagLastQueueCount) * 1000.0f / dt_ms;

  Serial.printf("[Rec] Loop=%.1f Hz | Queue=%.1f Hz | cal=%d | max_body=%u us | "
                "i2c_fail=%u | active=%d\n",
                loop_hz, queue_hz, (int)imu_is_calibrated(),
                (unsigned)g_diagMaxBodyUs, (unsigned)g_imuReadFail, (int)g_recActive);

  g_diagMaxBodyUs = 0;
  g_diagLastLoopCount  = loop_now;
  g_diagLastQueueCount = queue_now;
  g_diagLastLogMs      = now;
}

// ==================== WEB ====================
inline void recorder_register_endpoints(WebServer &server) {
  server.on("/start_recording", HTTP_POST, [&server]() {
    StaticJsonDocument<256> doc;
    if (deserializeJson(doc, server.arg("plain"))) {
      server.send(400, "application/json", "{\"error\":\"bad json\"}"); return;
    }
    String sessionId = doc["session_id"] | "";
    if (sessionId.length() == 0) {
      server.send(400, "application/json", "{\"error\":\"missing session_id\"}"); return;
    }
    bool ok = recorder_start(sessionId);
    server.send(ok ? 200 : 409, "application/json",
                ok ? "{\"status\":\"recording\"}" : "{\"error\":\"already recording\"}");
  });

  server.on("/stop_recording", HTTP_POST, [&server]() {
    recorder_stop();
    server.send(200, "application/json", "{\"status\":\"stopped\"}");
  });

  server.on("/reset_state", HTTP_POST, [&server]() {
    recorder_reset_state();
    server.send(200, "application/json", "{\"status\":\"reset\"}");
  });

  server.on("/set_action", HTTP_POST, [&server]() {
    StaticJsonDocument<128> doc;
    if (deserializeJson(doc, server.arg("plain"))) {
      server.send(400, "application/json", "{\"error\":\"bad json\"}"); return;
    }
    int aid = doc["action_id"] | -1;
    g_recCurrentAction = (aid >= 0 && aid < ACTION_COUNT) ? aid : ACT_NONE;
    server.send(200, "application/json", "{\"status\":\"ok\"}");
  });

  server.on("/time", HTTP_GET, [&server]() {
    char b[48];
    snprintf(b, sizeof(b), "{\"millis\":%lu}", (unsigned long)millis());
    server.send(200, "application/json", b);
  });

  server.on("/status", HTTP_GET, [&server]() {
    StaticJsonDocument<1024> doc;
    char devId[20];
    snprintf(devId, sizeof(devId), "%012llX", (unsigned long long)ESP.getEfuseMac());
    doc["device_id"]      = devId;
    doc["fw"]             = FW_VERSION;
    doc["sample_rate_hz"] = REC_SAMPLE_RATE_HZ;
    doc["accel_range_g"]  = IMU_ACCEL_RANGE_G;
    doc["gyro_range_dps"] = IMU_GYRO_RANGE_DPS;
    doc["battery_pct"]    = (int)g_batteryPercent;
    doc["active"]         = (bool)g_recActive;
    doc["session_id"]     = g_recSessionId;
    doc["samples"]        = g_recSamplesTotal;
    doc["batches_sent"]   = g_recBatchesSent;
    doc["batches_failed"] = g_recBatchesFailed;
    doc["dropped"]        = g_recDropped;
    doc["queue_len"]      = g_sampleQueue ? (int)uxQueueMessagesWaiting(g_sampleQueue) : 0;
    doc["current_action"] = g_recCurrentAction;
    doc["imu_ready"]      = (bool)g_imuReady;
    doc["imu_calibrated"] = (bool)imu_is_calibrated();
    doc["imu_i2c_fail"]   = (uint32_t)g_imuReadFail;
    JsonObject off = doc.createNestedObject("imu_offsets");
    off["ax_mg"] = offsetAccX;  off["ay_mg"] = offsetAccY;
    off["gx_mdps"] = offsetGyroX; off["gy_mdps"] = offsetGyroY; off["gz_mdps"] = offsetGyroZ;
    doc["wifi_rssi"]      = WiFi.RSSI();
    doc["diag_uptime_ms"] = millis();
    String out;
    serializeJson(doc, out);
    server.send(200, "application/json", out);
  });
}

#endif