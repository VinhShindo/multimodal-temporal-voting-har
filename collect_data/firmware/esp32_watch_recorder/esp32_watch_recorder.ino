#include <lvgl.h>
#include <TFT_eSPI.h>
#include "lv_conf.h"
#include "CST816S.h"
#include "imu_sensor.h"
#include "max30102_sensor.h"
#include "data_recorder.h"

#include <WiFi.h>
#include <NTPClient.h>
#include <WiFiUdp.h>
#include <WebServer.h>
#include <time.h>
#include <math.h>

// ============================================================
//  ★★★ CẤU HÌNH — SỬA 3 DÒNG NÀY TRƯỚC KHI NẠP ★★★
// ============================================================
static const char* WIFI_SSID     = "AIoT Lab";
static const char* WIFI_PASSWORD = "aiotlab@123";
static const char* BACKEND_URL   = "http://192.168.161.47:5248";
// ============================================================
// Lưu ý: thời gian của dữ liệu IMU KHÔNG phụ thuộc NTP/đồng hồ watch.
// collector.py đo clock offset với watch qua GET /time (đồng hồ PC là mốc chung với video).
// NTP chỉ dùng để hiển thị giờ trên màn hình.

static constexpr long GMT_OFFSET_SECONDS = 7L * 3600L;

static constexpr uint16_t SCREEN_WIDTH  = 240;
static constexpr uint16_t SCREEN_HEIGHT = 240;
static constexpr uint8_t PIN_BATTERY   = 1;
static constexpr uint8_t PIN_BACKLIGHT = 2;

TFT_eSPI tft = TFT_eSPI();
CST816S  touch(6, 7, 13, 5);

WebServer server(80);
WiFiUDP   ntpUDP;
NTPClient timeClient(ntpUDP, "pool.ntp.org", 0, 60000);

static bool imuOk   = false;
static bool maxOk   = false;
static bool wifiOk  = false;
static bool ntpOk   = false;
static bool serverStarted = false;

static unsigned long lastImuRetryMs  = 0;
static unsigned long lastMaxRetryMs  = 0;
static unsigned long lastWifiRetryMs = 0;
static unsigned long lastNtpRetryMs  = 0;

// MAX30102 đọc ở main loop (có khóa I2C)
static unsigned long lastMaxReadMs   = 0;
#define MAX_READ_INTERVAL_MS 250   // 10 Hz

#define SENSOR_RETRY_MS 10000UL
#define WIFI_RETRY_MS   20000UL
#define WIFI_CONN_TIMEOUT_MS 10000UL

static int currentBatteryPercent = 0;

static lv_disp_draw_buf_t drawBuf;
static lv_color_t *lvBuf = nullptr;
static constexpr uint16_t LVGL_BUF_ROWS = 10;

static lv_obj_t *batteryArc, *batteryLabel;
static lv_obj_t *timeLabel, *dateLabel;
static lv_obj_t *heartRateLabel, *heartBpmLabel;
static lv_obj_t *recDot, *recSessionLabel, *recCountLabel, *recActionLabel;

#define FONT_TIME_BIG   &lv_font_montserrat_32
#define FONT_TIME_SMALL &lv_font_montserrat_14
#define FONT_HR         &lv_font_montserrat_24
#define FONT_NORMAL     &lv_font_montserrat_14
#define FONT_SMALL      &lv_font_montserrat_12

// ============================================================
//                    COMPILE TIME (fallback hiển thị giờ)
// ============================================================
static time_t compileTimestampUTC = 0;

static time_t dateTimeToEpoch(int year, int month, int day,
                              int hour, int minute, int second) {
  if (month <= 2) { month += 12; year -= 1; }
  int a = year / 100;
  int b = 2 - a + a / 4;
  long jd = (long)(365.25 * (year + 4716)) + (int)(30.6001 * (month + 1))
            + day + b - 1524;
  long days = jd - 2440588L;
  return days * 86400L + hour * 3600L + minute * 60L + second;
}

static void parseCompileTime() {
  const char *date = __DATE__;
  const char *months[] = {"Jan","Feb","Mar","Apr","May","Jun",
                          "Jul","Aug","Sep","Oct","Nov","Dec"};
  int month = 0, day = 0, year = 0;
  char ms[4];
  sscanf(date, "%3s %d %d", ms, &day, &year);
  for (int i = 0; i < 12; i++)
    if (strcmp(ms, months[i]) == 0) { month = i + 1; break; }
  int hh = 0, mm = 0, ss = 0;
  sscanf(__TIME__, "%d:%d:%d", &hh, &mm, &ss);
  long localEpoch = dateTimeToEpoch(year, month, day, hh, mm, ss);
  compileTimestampUTC = localEpoch - GMT_OFFSET_SECONDS;
}

// ============================================================
//                    LVGL DRIVER
// ============================================================
static lv_color_t rgb(uint32_t hex) { return lv_color_hex(hex); }

static void displayFlush(lv_disp_drv_t *drv, const lv_area_t *area,
                         lv_color_t *color_p) {
  uint32_t w = area->x2 - area->x1 + 1;
  uint32_t h = area->y2 - area->y1 + 1;
  tft.startWrite();
  tft.setAddrWindow(area->x1, area->y1, w, h);
  tft.pushColors((uint16_t *)&color_p->full, w * h, true);
  tft.endWrite();
  lv_disp_flush_ready(drv);
}

void my_touchpad_read(lv_indev_drv_t *, lv_indev_data_t *data) {
  wireLock();
  bool touched = touch.available();
  int tx = touch.data.x;
  int ty = touch.data.y;
  wireUnlock();

  if (!touched) {
    data->state = LV_INDEV_STATE_REL;
  } else {
    data->state = LV_INDEV_STATE_PR;
    data->point.x = tx;
    data->point.y = SCREEN_HEIGHT - 1 - ty;
  }
}

// ============================================================
//                       UI
// ============================================================
static void createUi() {
  lv_obj_t *scr = lv_scr_act();
  lv_obj_clear_flag(scr, LV_OBJ_FLAG_SCROLLABLE);
  lv_obj_set_style_bg_color(scr, rgb(0x0A0D15), 0);
  lv_obj_set_style_bg_opa(scr, LV_OPA_COVER, 0);

  batteryArc = lv_arc_create(scr);
  lv_obj_set_size(batteryArc, 224, 224);
  lv_obj_center(batteryArc);
  lv_arc_set_rotation(batteryArc, 135);
  lv_arc_set_bg_angles(batteryArc, 0, 270);
  lv_arc_set_range(batteryArc, 0, 100);
  lv_arc_set_value(batteryArc, 75);
  lv_obj_remove_style(batteryArc, nullptr, LV_PART_KNOB);
  lv_obj_clear_flag(batteryArc, LV_OBJ_FLAG_CLICKABLE);
  lv_obj_set_style_arc_width(batteryArc, 6, LV_PART_MAIN);
  lv_obj_set_style_arc_width(batteryArc, 6, LV_PART_INDICATOR);
  lv_obj_set_style_arc_color(batteryArc, rgb(0x141E33), LV_PART_MAIN);
  lv_obj_set_style_arc_color(batteryArc, rgb(0x66D9A0), LV_PART_INDICATOR);

  batteryLabel = lv_label_create(scr);
  lv_label_set_text(batteryLabel, "0%");
  lv_obj_set_style_text_font(batteryLabel, FONT_SMALL, 0);
  lv_obj_set_style_text_color(batteryLabel, rgb(0x66D9A0), 0);
  lv_obj_align(batteryLabel, LV_ALIGN_TOP_MID, 0, 20);

  timeLabel = lv_label_create(scr);
  lv_label_set_text(timeLabel, "10:09");
  lv_obj_set_style_text_font(timeLabel, FONT_TIME_BIG, 0);
  lv_obj_set_style_text_color(timeLabel, rgb(0xF5F8FA), 0);
  lv_obj_align(timeLabel, LV_ALIGN_TOP_MID, 0, 42);

  dateLabel = lv_label_create(scr);
  lv_label_set_text(dateLabel, "Mon, 01 Jan 2026");
  lv_obj_set_style_text_font(dateLabel, FONT_TIME_SMALL, 0);
  lv_obj_set_style_text_color(dateLabel, rgb(0x91A5C2), 0);
  lv_obj_align(dateLabel, LV_ALIGN_TOP_MID, 0, 74);

  lv_obj_t *hrCard = lv_obj_create(scr);
  lv_obj_clear_flag(hrCard, LV_OBJ_FLAG_SCROLLABLE);
  lv_obj_set_size(hrCard, 140, 44);
  lv_obj_align(hrCard, LV_ALIGN_TOP_MID, 0, 100);
  lv_obj_set_style_radius(hrCard, 12, 0);
  lv_obj_set_style_bg_color(hrCard, rgb(0x101826), 0);
  lv_obj_set_style_border_width(hrCard, 1, 0);
  lv_obj_set_style_border_color(hrCard, rgb(0x1F2A41), 0);
  lv_obj_set_style_pad_all(hrCard, 2, 0);
  lv_obj_set_flex_flow(hrCard, LV_FLEX_FLOW_ROW);
  lv_obj_set_flex_align(hrCard, LV_FLEX_ALIGN_CENTER,
                        LV_FLEX_ALIGN_CENTER, LV_FLEX_ALIGN_CENTER);
  lv_obj_set_style_pad_column(hrCard, 8, 0);

  lv_obj_t *hrIcon = lv_label_create(hrCard);
  lv_label_set_text(hrIcon, "H");
  lv_obj_set_style_text_color(hrIcon, rgb(0xFF4D73), 0);
  lv_obj_set_style_text_font(hrIcon, FONT_HR, 0);

  heartRateLabel = lv_label_create(hrCard);
  lv_label_set_text(heartRateLabel, "--");
  lv_obj_set_style_text_font(heartRateLabel, FONT_HR, 0);
  lv_obj_set_style_text_color(heartRateLabel, rgb(0xFFFFFF), 0);

  heartBpmLabel = lv_label_create(hrCard);
  lv_label_set_text(heartBpmLabel, "bpm");
  lv_obj_set_style_text_font(heartBpmLabel, FONT_SMALL, 0);
  lv_obj_set_style_text_color(heartBpmLabel, rgb(0xD0D8E3), 0);

  lv_obj_t *recCard = lv_obj_create(scr);
  lv_obj_clear_flag(recCard, LV_OBJ_FLAG_SCROLLABLE);
  lv_obj_set_size(recCard, 200, 68);
  lv_obj_align(recCard, LV_ALIGN_TOP_MID, 0, 152);
  lv_obj_set_style_radius(recCard, 12, 0);
  lv_obj_set_style_bg_color(recCard, rgb(0x101826), 0);
  lv_obj_set_style_border_width(recCard, 1, 0);
  lv_obj_set_style_border_color(recCard, rgb(0x1F2A41), 0);
  lv_obj_set_style_pad_all(recCard, 6, 0);

  recDot = lv_label_create(recCard);
  lv_label_set_text(recDot, LV_SYMBOL_BULLET);
  lv_obj_set_style_text_font(recDot, FONT_NORMAL, 0);
  lv_obj_set_style_text_color(recDot, rgb(0x444C5C), 0);
  lv_obj_align(recDot, LV_ALIGN_TOP_LEFT, 4, 0);

  lv_obj_t *recTitle = lv_label_create(recCard);
  lv_label_set_text(recTitle, "IDLE");
  lv_obj_set_style_text_font(recTitle, FONT_NORMAL, 0);
  lv_obj_set_style_text_color(recTitle, rgb(0x91A5C2), 0);
  lv_obj_align_to(recTitle, recDot, LV_ALIGN_OUT_RIGHT_MID, 4, 0);

  recSessionLabel = lv_label_create(recCard);
  lv_label_set_text(recSessionLabel, "session: --");
  lv_obj_set_style_text_font(recSessionLabel, FONT_SMALL, 0);
  lv_obj_set_style_text_color(recSessionLabel, rgb(0x91A5C2), 0);
  lv_obj_align(recSessionLabel, LV_ALIGN_TOP_LEFT, 4, 22);

  recCountLabel = lv_label_create(recCard);
  lv_label_set_text(recCountLabel, "samples: 0");
  lv_obj_set_style_text_font(recCountLabel, FONT_SMALL, 0);
  lv_obj_set_style_text_color(recCountLabel, rgb(0x91A5C2), 0);
  lv_obj_align(recCountLabel, LV_ALIGN_TOP_LEFT, 4, 36);

  recActionLabel = lv_label_create(recCard);
  lv_label_set_text(recActionLabel, "action: --");
  lv_obj_set_style_text_font(recActionLabel, FONT_SMALL, 0);
  lv_obj_set_style_text_color(recActionLabel, rgb(0x66D9A0), 0);
  lv_obj_align(recActionLabel, LV_ALIGN_TOP_LEFT, 4, 50);
}

static void updateRecUi() {
  if (g_recActive) {
    lv_obj_set_style_text_color(recDot, rgb(0xFF3B3B), 0);
    lv_label_set_text_fmt(recSessionLabel, "REC %s", g_recSessionId.c_str());
    lv_label_set_text_fmt(recCountLabel, "samples: %u", (unsigned)g_recSamplesTotal);
    int a = g_recCurrentAction;
    if (a >= 0 && a < ACTION_COUNT) {
      lv_label_set_text_fmt(recActionLabel, "action: %s", ACTION_NAMES[a]);
    } else {
      lv_label_set_text(recActionLabel, "action: background");
    }
  } else {
    lv_obj_set_style_text_color(recDot, rgb(0x444C5C), 0);
    lv_label_set_text(recSessionLabel, "session: --");
    lv_label_set_text_fmt(recCountLabel, "last: %u samples", (unsigned)g_recSamplesTotal);
    lv_label_set_text(recActionLabel, "action: --");
  }
}

// ============================================================
//                    BATTERY
// ============================================================
#define BATTERY_CALIBRATION 1.12f

static float readBatteryVoltage() {
  constexpr int N = 24;
  uint32_t sum = 0;
  for (int i = 0; i < N; i++) {
    sum += analogRead(PIN_BATTERY);
    delayMicroseconds(250);
  }
  float raw = (float)sum / N;
  return raw * (3.3f / 4095.0f) * 3.0f * BATTERY_CALIBRATION;
}

static int batteryPercentFromVoltage(float v) {
  struct P { float v; int p; };
  static constexpr P curve[] = {
    {4.20f,100},{4.10f,90},{4.00f,80},{3.90f,65},{3.80f,45},
    {3.70f,25},{3.60f,12},{3.50f,5},{3.30f,0}
  };
  if (v >= curve[0].v) return 100;
  const size_t n = sizeof(curve)/sizeof(curve[0]);
  if (v <= curve[n-1].v) return 0;
  for (size_t i = 0; i < n - 1; i++) {
    if (v <= curve[i].v && v >= curve[i+1].v) {
      float r = (v - curve[i+1].v) / (curve[i].v - curve[i+1].v);
      return (int)roundf(curve[i+1].p + r * (curve[i].p - curve[i+1].p));
    }
  }
  return 0;
}

static void updateBatteryUi() {
  static bool init = false;
  static float filt = 3.9f;
  float raw = readBatteryVoltage();
  if (!init) { filt = raw; init = true; }
  else filt = 0.85f * filt + 0.15f * raw;
  int p = batteryPercentFromVoltage(filt);
  currentBatteryPercent = p;
  g_batteryPercent = p;                 // báo cho /status (metadata dataset)
  lv_arc_set_value(batteryArc, p);
  lv_label_set_text_fmt(batteryLabel, "%d%%", p);
  lv_color_t color = rgb(0x66D9A0);
  if (p <= 15) color = rgb(0xFF4D5E);
  else if (p <= 35) color = rgb(0xFFB84D);
  lv_obj_set_style_arc_color(batteryArc, color, LV_PART_INDICATOR);
  lv_obj_set_style_text_color(batteryLabel, color, 0);
}

// ============================================================
//                    CLOCK (chỉ hiển thị)
// ============================================================
static void updateClockUi() {
  time_t localTime;
  if (ntpOk) {
    localTime = timeClient.getEpochTime() + GMT_OFFSET_SECONDS;
  } else {
    localTime = compileTimestampUTC + (millis()/1000) + GMT_OFFSET_SECONDS;
  }
  struct tm t;
  gmtime_r(&localTime, &t);

  char bt[8], bd[32];
  strftime(bt, sizeof(bt), "%H:%M", &t);
  const char *days[]   = {"Sun","Mon","Tue","Wed","Thu","Fri","Sat"};
  const char *months[] = {"Jan","Feb","Mar","Apr","May","Jun",
                          "Jul","Aug","Sep","Oct","Nov","Dec"};
  snprintf(bd, sizeof(bd), "%s, %02d %s %d",
           days[t.tm_wday], t.tm_mday, months[t.tm_mon], t.tm_year + 1900);
  lv_label_set_text(timeLabel, bt);
  lv_label_set_text(dateLabel, bd);
}

// ============================================================
//                    HEART RATE UI
// ============================================================
static void updateHeartRateUi() {
  if (!maxOk) {
    lv_label_set_text(heartRateLabel, "--");
    lv_obj_set_style_text_color(heartRateLabel, rgb(0x666666), 0);
    lv_obj_set_style_text_color(heartBpmLabel, rgb(0x666666), 0);
    return;
  }
  float bpm = get_bpm();
  bool finger = is_finger_detected();
  if (!finger) {
    lv_label_set_text(heartRateLabel, "--");
    lv_obj_set_style_text_color(heartRateLabel, rgb(0x666666), 0);
    lv_obj_set_style_text_color(heartBpmLabel, rgb(0x666666), 0);
  } else if (bpm < 1) {
    lv_label_set_text(heartRateLabel, "--");
    lv_obj_set_style_text_color(heartRateLabel, rgb(0xFFB84D), 0);
    lv_obj_set_style_text_color(heartBpmLabel, rgb(0xFFB84D), 0);
  } else {
    lv_label_set_text_fmt(heartRateLabel, "%d", (int)bpm);
    lv_obj_set_style_text_color(heartRateLabel, rgb(0xFFFFFF), 0);
    lv_obj_set_style_text_color(heartBpmLabel, rgb(0xD0D8E3), 0);
  }
}

// ============================================================
//                    WIFI / NTP
// ============================================================
enum WifiState { WIFI_IDLE, WIFI_CONNECTING };
static WifiState wifiState = WIFI_IDLE;
static unsigned long wifiStartMs = 0;

static void startWifiAttempt() {
  WiFi.mode(WIFI_STA);
  WiFi.setSleep(false);                 // tắt power-save: giảm jitter HTTP/ping /time
  WiFi.begin(WIFI_SSID, WIFI_PASSWORD);
}

static void handleWifiStateMachine(unsigned long now) {
  if (wifiState == WIFI_CONNECTING) {
    if (WiFi.status() == WL_CONNECTED) {
      wifiOk = true;
      wifiState = WIFI_IDLE;
      WiFi.setSleep(false);
      Serial.println("[WiFi] Connected");
      Serial.print("[WiFi] IP: "); Serial.println(WiFi.localIP());  // → dùng cho --watch http://IP
      timeClient.begin();
      ntpOk = timeClient.update();
      Serial.println(ntpOk ? "[NTP] Synced" : "[NTP] Failed, retry later");

      if (!serverStarted) {
        server.begin();
        serverStarted = true;
        Serial.println("[HTTP] Server on :80");
      }
    } else if (now - wifiStartMs > WIFI_CONN_TIMEOUT_MS) {
      wifiState = WIFI_IDLE;
      Serial.println("[WiFi] Timeout, retry later");
    }
    return;
  }

  if (!wifiOk) {
    if (now - lastWifiRetryMs >= WIFI_RETRY_MS) {
      lastWifiRetryMs = now;
      Serial.println("[WiFi] Retry...");
      startWifiAttempt();
      wifiState = WIFI_CONNECTING;
      wifiStartMs = now;
    }
    return;
  }

  if (WiFi.status() != WL_CONNECTED) {
    wifiOk = false;
    ntpOk  = false;
    Serial.println("[WiFi] Lost");
    return;
  }

  if (!ntpOk && now - lastNtpRetryMs >= WIFI_RETRY_MS) {
    lastNtpRetryMs = now;
    ntpOk = timeClient.update();
    if (ntpOk) Serial.println("[NTP] Synced");
  }
}

// ============================================================
//                       SETUP
// ============================================================
void setup() {
  Serial.begin(115200);
  delay(200);
  Serial.printf("\n=== ESP32 Watch Recorder %s ===\n", FW_VERSION);

  WiFi.mode(WIFI_STA);
  WiFi.setSleep(false);

  analogReadResolution(12);
  analogSetPinAttenuation(PIN_BATTERY, ADC_11db);

  Wire.begin(6, 7);
  delay(100);
  Wire.beginTransmission(0x15); Wire.write(0xEC); Wire.write(0x00);
  Wire.endTransmission(); delay(50);
  Wire.beginTransmission(0x15); Wire.write(0xED); Wire.write(0x00);
  Wire.endTransmission(); delay(50);

  lv_init();
  pinMode(PIN_BACKLIGHT, OUTPUT);
  digitalWrite(PIN_BACKLIGHT, HIGH);
  tft.begin();
  tft.setRotation(0);
  touch.begin();

  imuOk = imu_init();
  maxOk = init_max30102();
  Serial.printf("[Init] IMU=%d MAX30102=%d\n", imuOk, maxOk);

  size_t bufSz = SCREEN_WIDTH * LVGL_BUF_ROWS * sizeof(lv_color_t);
  if (psramFound()) {
    lvBuf = (lv_color_t *)heap_caps_malloc(bufSz, MALLOC_CAP_SPIRAM);
  }
  if (!lvBuf) lvBuf = (lv_color_t *)malloc(bufSz);
  lv_disp_draw_buf_init(&drawBuf, lvBuf, NULL, SCREEN_WIDTH * LVGL_BUF_ROWS);

  static lv_disp_drv_t dispDrv;
  lv_disp_drv_init(&dispDrv);
  dispDrv.hor_res = SCREEN_WIDTH;
  dispDrv.ver_res = SCREEN_HEIGHT;
  dispDrv.flush_cb = displayFlush;
  dispDrv.draw_buf = &drawBuf;
  lv_disp_drv_register(&dispDrv);

  static lv_indev_drv_t indevDrv;
  lv_indev_drv_init(&indevDrv);
  indevDrv.type = LV_INDEV_TYPE_POINTER;
  indevDrv.read_cb = my_touchpad_read;
  lv_indev_drv_register(&indevDrv);

  parseCompileTime();

  createUi();
  updateBatteryUi();
  updateClockUi();
  updateHeartRateUi();
  updateRecUi();

  recorder_begin(String(BACKEND_URL));
  g_imuReady = imuOk;

  recorder_register_endpoints(server);
  server.on("/", HTTP_GET, []() {
    server.send(200, "text/plain",
                "ESP32 Watch Recorder. POST /start_recording /stop_recording "
                "/set_action /reset_state. GET /status /time");
  });

  startWifiAttempt();
  wifiState = WIFI_CONNECTING;
  wifiStartMs = millis();
}

// ============================================================
//                        LOOP
// ============================================================
void loop() {
  static uint32_t lastLvglTick = millis();
  static uint32_t lastUiMs     = 0;
  static uint32_t lastClockMs  = 0;
  static uint32_t lastBatMs    = 0;

  uint32_t now = millis();

  if (serverStarted) server.handleClient();

  handleWifiStateMachine(now);
  if (ntpOk) timeClient.update();

  // Retry sensor: giữ khóa I2C vì sampling task đang dùng chung bus
  if (!imuOk && now - lastImuRetryMs >= SENSOR_RETRY_MS) {
    lastImuRetryMs = now;
    Serial.println("[Retry] IMU");
    wireLock();
    imuOk = imu_init();
    wireUnlock();
    g_imuReady = imuOk;
  }
  if (!maxOk && now - lastMaxRetryMs >= SENSOR_RETRY_MS) {
    lastMaxRetryMs = now;
    Serial.println("[Retry] MAX30102");
    wireLock();
    maxOk = init_max30102();
    wireUnlock();
  }

  // MAX30102 đọc ở main loop — 10 Hz, có khóa I2C để không đụng IMU task
  if (maxOk && now - lastMaxReadMs >= MAX_READ_INTERVAL_MS) {
    if (xSemaphoreTake(g_wireMutex, 0) == pdTRUE) {   // try-lock, không chờ
        lastMaxReadMs = now;
        update_max30102();
        xSemaphoreGive(g_wireMutex);
    }
    // Nếu mutex đang bận → bỏ qua cycle này, MAX30102 sẽ đọc lần sau
}

  uint32_t el = now - lastLvglTick;
  if (el > 0) { lv_tick_inc(el); lastLvglTick = now; }

  recorder_diag_tick(now);

  if (now - lastUiMs >= 250) {
    lastUiMs = now;
    updateHeartRateUi();
    updateRecUi();
  }
  if (now - lastClockMs >= 1000) { lastClockMs = now; updateClockUi(); }
  if (now - lastBatMs >= 3000)   { lastBatMs = now;   updateBatteryUi(); }

  lv_timer_handler();

  yield();
  delay(5);
}
