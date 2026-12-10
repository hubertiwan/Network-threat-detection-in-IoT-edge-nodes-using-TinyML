/*
 Funcjonalnosci (jednocześnie):
   1. IDS na żywo: łączy się z WiFi, nasłuchuje na TCP 5000, dostaje okna ruchu (20 surowych cech statystycznych) z laptopa (replay_sender.py albo
      pomiar_logger.py), normalizuje je, kwantyzuje do int8, uruchamia model TFLM INT8 i odsyła wynik "PRED,<klasa>,<pewnosc%>,<czas_us>\n".
   2. Pomiar energii: osobne zadanie FreeRTOS na rdzeniu 0 co ok. 2 ms czyta INA219 (napięcie szyny i napięcie na boczniku 0,1 Ω), liczy prąd i moc,
      uśrednia je i co 200 ms wypisuje linię PWR na port szeregowy.
   3. Czujnik środowiska: co 2 s czyta AM2320 (temperatura, wilgotność) i wypisuje linię ENV. To "normalne" zadanie urządzenia IoT, obok którego działa IDS.
   4. Testy energii na komendę z portu szeregowego (idle / inferencja w pętli / sekwencja automatyczna / test na żywo) — wynik jako linia SUM.
*/

#include <Arduino.h>
#include <WiFi.h>
#include <Wire.h>
#include <Adafruit_INA219.h>
#include <Adafruit_AM2320.h>

#include "model_data.h"
#include "scaler_data.h"
#include "class_names.h"
#include "test_sample.h"

// TensorFlow Lite Micro (TFLM):
//  - pakiet esp32 w wersji 3.x ma TFLM wbudowane (komponent esp-tflite-micro od Espressif, z przyspieszeniem ESP-NN) — nic nie trzeba doinstalowywać;
//  - pakiet esp32 w wersji 2.x nie ma TFLM, wtedy używamy biblioteki Chirale_TensorFlowLite (Menedżer bibliotek).
#if ESP_ARDUINO_VERSION_MAJOR < 3
  #include <Chirale_TensorFlowLite.h>
#endif
#include "tensorflow/lite/micro/micro_mutable_op_resolver.h"
#include "tensorflow/lite/micro/micro_interpreter.h" 

#define USE_CNN 0     // 0 = MLP (20 statystyk), 1 = 1D CNN (32x10)

const char* WIFI_SSID = "";   // sieć 2,4 GHz (ESP32 nie widzi 5 GHz)
const char* WIFI_PASS = "";
const uint16_t TCP_PORT = 5000;

#define I2C_SDA        21
#define I2C_SCL        22
#define I2C_FREQ_HZ    100000     // AM2320 obsługuje I2C tylko do 100 kHz

#define R_SHUNT_OHM    0.1f        // bocznik na płytce INA219 (Adafruit: 0,1 Ω)
#define REPORT_MS      200         // co ile ms linia PWR
#define ENV_PERIOD_MS  3000        // AM2320: odczyt nie częściej niż co 2 s (z zapasem)
#define T_ALERT_C      35.0f       // próg alarmu temperatury
#define SETTLE_MS      2000        // odczekanie przed startem pomiaru w teście

#define FW_VERSION     "1.0"

// MODEL

#if USE_CNN
  #define MODEL_NAME "CNN"
  #define N_INPUTS   (32 * 10)     // 32 pakiety x 10 cech
  #define N_FEAT     10
  // normalizacja StandardScaler: (x - średnia) / odchylenie, osobno dla każdej z 10 cech pakietu
  #define NORMALIZE(i, v) (((v) - seq_mean[(i) % N_FEAT]) / seq_scale[(i) % N_FEAT])
#else
  #define MODEL_NAME "MLP"
  #define N_INPUTS   20                 // 20 statystyk okna
  // normalizacja StandardScaler: (x - średnia) / odchylenie, osobno dla każdej z 20 cech
  #define NORMALIZE(i, v) (((v) - stats_mean[(i)]) / stats_scale[(i)])
#endif
#define N_OUTPUTS 15

constexpr int kTensorArenaSize = 24 * 1024;
alignas(16) static uint8_t tensor_arena[kTensorArenaSize];

static const tflite::Model* g_model = nullptr;
static tflite::MicroInterpreter* g_interp = nullptr;
static TfLiteTensor* g_in = nullptr;
static TfLiteTensor* g_out = nullptr;


// CZUJNIKI I ICH WSPÓŁDZIELENIE

// Dwa zadania (pomiar mocy na rdzeniu 0 i główna pętla na rdzeniu 1) używają tej samej magistrali I2C. Mutex gwarantuje, że w danej chwili rozmawia z nią tylko jedno z nich (inaczej transakcje by się przeplatały).
static SemaphoreHandle_t g_i2cMutex = nullptr;
static Adafruit_INA219 g_ina;
static Adafruit_AM2320 g_am(&Wire);
static volatile bool g_inaOk = false;
static bool g_amOk = false;

// Typy (struct, enum) muszą stać PRZED pierwszą funkcją — Arduino IDE wstawia automatyczne prototypy funkcji właśnie w tym miejscu. Akumulator pomiarów mocy (sumy, z których liczymy średnie i odchylenie)
struct PowerAcc {
  uint32_t n;
  double sumV, sumI, sumI2, sumP;
  float maxI;
  void reset() { n = 0; sumV = sumI = sumI2 = sumP = 0.0; maxI = -1e9f; }
  void add(float v, float i, float p) {
    n++; sumV += v; sumI += i; sumI2 += (double)i * i; sumP += p;
    if (i > maxI) maxI = i;
  }
};
enum TestKind { TEST_IDLE, TEST_INFER };   // rodzaj testu energii

static portMUX_TYPE g_accMux = portMUX_INITIALIZER_UNLOCKED;
static PowerAcc g_accReport;            // okno raportowe (200 ms)
static PowerAcc g_accTest;              // cały test (np. 30 s)
static volatile bool g_testActive = false;


// STAN PROGRAMU

static WiFiServer g_server(TCP_PORT);
static WiFiClient g_client;
static bool g_wifiWanted = true;       
static bool g_wifiSleep = true;         
static bool g_envEnabled = true;
static const char* g_modeTag = "IDS"; // nazwa trybu w liniach PWR
static String g_serialLine;
static String g_tcpLine;

static uint32_t g_lastReportMs = 0;
static uint32_t g_lastEnvMs = 0;
static float g_lastT = NAN, g_lastRH = NAN;

// Statystyki IDS
static uint32_t g_windows = 0, g_alerts = 0;

// Test "na żywo" (livetest) — nieblokujący
static bool g_liveActive = false;
static uint32_t g_liveStartMs = 0, g_liveDurMs = 0, g_liveSettleEndMs = 0;
static uint32_t g_liveWindows = 0;
static double g_liveSumUs = 0.0;


// ZADANIE POMIARU MOCY (rdzeń 0)

// Co iterację: odczyt napięcia na boczniku (Vsh) i napięcia szyny (Vbus).
//   I [mA] = Vsh [mV] / R [Ω]     (prawo Ohma; 10 µV rozdzielczości -> 0,1 mA)
//   P [mW] = Vbus [V] * I [mA]    (Vbus = napięcie na VIN-, czyli na zasilaniu płytki)
// vTaskDelay(1) oddaje procesor na 1 ms (tick FreeRTOS), żeby nie zagłodzić zadań WiFi i zadania bezczynności (watchdog). Daje to ok. 400-500 próbek/s.
void powerTask(void*) {
  for (;;) {
    if (g_inaOk && xSemaphoreTake(g_i2cMutex, pdMS_TO_TICKS(50)) == pdTRUE) {
      float vsh_mV = g_ina.getShuntVoltage_mV();
      float vbus_V = g_ina.getBusVoltage_V();
      xSemaphoreGive(g_i2cMutex);
      float i_mA = vsh_mV / R_SHUNT_OHM;
      float p_mW = vbus_V * i_mA;
      portENTER_CRITICAL(&g_accMux);
      g_accReport.add(vbus_V, i_mA, p_mW);
      if (g_testActive) g_accTest.add(vbus_V, i_mA, p_mW);
      portEXIT_CRITICAL(&g_accMux);
    }
    vTaskDelay(1);
  }
}

PowerAcc snapshotAndReset(PowerAcc& a) {
  portENTER_CRITICAL(&g_accMux);
  PowerAcc copy = a;
  a.reset();
  portEXIT_CRITICAL(&g_accMux);
  return copy;
}

// Linia PWR co REPORT_MS — średnie z ostatniego okna
void serviceTelemetry() {
  uint32_t now = millis();
  if (now - g_lastReportMs < REPORT_MS) return;
  g_lastReportMs = now;
  PowerAcc a = snapshotAndReset(g_accReport);
  if (a.n == 0) return;
  Serial.printf("PWR,%lu,%s,%lu,%.3f,%.2f,%.2f,%.1f\n",
                (unsigned long)now, g_modeTag, (unsigned long)a.n,
                a.sumV / a.n, a.sumI / a.n, a.maxI, a.sumP / a.n);
}


// AM2320 — temperatura i wilgotność
bool readEnv(float& t, float& rh) {
  if (xSemaphoreTake(g_i2cMutex, pdMS_TO_TICKS(500)) != pdTRUE) return false;
  uint32_t d = g_am.readRegister32(0x00);
  xSemaphoreGive(g_i2cMutex);
  if (d == 0xFFFFFFFF) return false;
  rh = (d >> 16) / 10.0f;
  uint16_t traw = d & 0xFFFF;
  t = (traw & 0x8000) ? -(float)(traw & 0x7FFF) / 10.0f : (float)traw / 10.0f;
  return true;
}

void serviceEnv() {
  if (!g_envEnabled) return;
  uint32_t now = millis();
  if (now - g_lastEnvMs < ENV_PERIOD_MS) return;
  g_lastEnvMs = now;
  float t, rh;
  if (readEnv(t, rh)) {
    g_amOk = true;        // czujnik odpowiada
    g_lastT = t; g_lastRH = rh;
    Serial.printf("ENV,%lu,%.1f,%.1f,%s\n", (unsigned long)now, t, rh,
                  (t > T_ALERT_C) ? "ALERT" : "OK");
  } else {
    Serial.printf("ENV,%lu,nan,nan,ERR\n", (unsigned long)now);
  }
}


// Model - przygotowanie wejścia i inferencja

// Kwantyzacja wejścia: q = round(x / S) + Z, obcięte do [-128, 127]
void loadInput(const float* raw) {
  const float s = g_in->params.scale;
  const int z = g_in->params.zero_point;
  for (int i = 0; i < N_INPUTS; i++) {
    int q = (int)lroundf(NORMALIZE(i, raw[i]) / s) + z;
    if (q < -128) q = -128;
    if (q > 127) q = 127;
    g_in->data.int8[i] = (int8_t)q;
  }
}

// Wynik
int readOutput(float* conf) {
  int best = 0;
  int8_t bestq = g_out->data.int8[0];
  for (int i = 1; i < N_OUTPUTS; i++) {
    if (g_out->data.int8[i] > bestq) { bestq = g_out->data.int8[i]; best = i; }
  }
  *conf = (bestq - g_out->params.zero_point) * g_out->params.scale;  // 0..0,996
  return best;
}

uint32_t invokeTimed() {
  uint32_t t0 = micros();
  g_interp->Invoke();
  return micros() - t0;
}

void setupModel() {
  g_model = tflite::GetModel(model_data);
  if (g_model->version() != TFLITE_SCHEMA_VERSION) {
    Serial.println("EVT,0,BLAD: wersja schematu modelu");
    while (true) delay(1000);
  }
  // Operacje MLP: FULLY_CONNECTED, SOFTMAX. CNN dodatkowo: EXPAND_DIMS, CONV_2D (Conv1D jest zamieniany na 2D), RESHAPE, MEAN (GlobalAvgPool).
  static tflite::MicroMutableOpResolver<10> resolver;
  resolver.AddFullyConnected();
  resolver.AddSoftmax();
  resolver.AddRelu();
  resolver.AddReshape();
  resolver.AddQuantize();
  resolver.AddDequantize();
  resolver.AddConv2D();
  resolver.AddExpandDims();
  resolver.AddMean();

  static tflite::MicroInterpreter interp(g_model, resolver, tensor_arena, kTensorArenaSize);
  g_interp = &interp;
  if (g_interp->AllocateTensors() != kTfLiteOk) {
    Serial.println("EVT,0,BLAD: AllocateTensors (za mala arena albo brak operacji)");
    while (true) delay(1000);
  }
  g_in = g_interp->input(0);
  g_out = g_interp->output(0);
  if ((int)g_in->bytes != N_INPUTS || g_in->type != kTfLiteInt8) {
    Serial.printf("EVT,0,BLAD: wejscie modelu ma %d bajtow, oczekiwano %d (zle USE_CNN?)\n",
                  (int)g_in->bytes, N_INPUTS);
    while (true) delay(1000);
  }
  Serial.printf("# Model %s: %u B flash, arena uzyta %u B z %d B\n", MODEL_NAME,
                model_data_len, (unsigned)g_interp->arena_used_bytes(), kTensorArenaSize);
}

void selfTest() {
  loadInput((const float*)test_sample);
  uint32_t us = invokeTimed();
  float conf;
  int cls = readOutput(&conf);
  Serial.printf("# SELFTEST: wynik %s (%.1f%%, %lu us), oczekiwano %s -> %s\n",
                class_names[cls], conf * 100.0f, (unsigned long)us, expected_name,
                (cls == expected_class) ? "OK" : "NIEZGODNE");
}

void bench(int n) {
  if (n < 10) n = 10;
  loadInput((const float*)test_sample);
  double sum = 0, sum2 = 0; uint32_t mn = UINT32_MAX, mx = 0;
  for (int k = 0; k < n; k++) {
    uint32_t us = invokeTimed();
    sum += us; sum2 += (double)us * us;
    if (us < mn) mn = us;
    if (us > mx) mx = us;
  }
  double mean = sum / n, sd = sqrt(fmax(0.0, sum2 / n - mean * mean));
  Serial.printf("# BENCH %s n=%d: srednia %.1f us, odch. %.1f us, min %lu, max %lu\n",
                MODEL_NAME, n, mean, sd, (unsigned long)mn, (unsigned long)mx);
}


// WiFi

void wifiOff() {
  if (g_client) g_client.stop();
  g_server.end();
  WiFi.disconnect(true);
  WiFi.mode(WIFI_OFF);
  Serial.printf("EVT,%lu,WIFI_OFF\n", (unsigned long)millis());
}

bool wifiOn() {
  WiFi.mode(WIFI_STA);
  WiFi.setSleep(g_wifiSleep);
  WiFi.begin(WIFI_SSID, WIFI_PASS);
  uint32_t t0 = millis();
  while (WiFi.status() != WL_CONNECTED && millis() - t0 < 20000) {
    serviceTelemetry();
    delay(50);
  }
  if (WiFi.status() != WL_CONNECTED) {
    Serial.printf("EVT,%lu,WIFI_BLAD (sprawdz SSID/haslo, siec 2,4 GHz)\n", (unsigned long)millis());
    return false;
  }
  WiFi.setSleep(g_wifiSleep);
  g_server.begin();
  g_server.setNoDelay(true);
  Serial.printf("EVT,%lu,WIFI_ON,%s,RSSI=%d,sleep=%d\n", (unsigned long)millis(),
                WiFi.localIP().toString().c_str(), WiFi.RSSI(), g_wifiSleep ? 1 : 0);
  return true;
}

bool wifiIsOn() { return WiFi.status() == WL_CONNECTED; }


// TESTY ENERGII
void printSum(const char* label, const PowerAcc& a, float dur_s,
                     uint32_t nInf, double tInfUs) {
  if (a.n == 0) {
    Serial.printf("EVT,%lu,BLAD: brak probek INA219 w tescie %s\n", (unsigned long)millis(), label);
    return;
  }
  double iMean = a.sumI / a.n;
  double iStd = sqrt(fmax(0.0, a.sumI2 / a.n - iMean * iMean));
  double pMean = a.sumP / a.n;
  Serial.printf("SUM,%s,%s,%d,%d,%.2f,%lu,%.3f,%.3f,%.3f,%.2f,%.2f,%lu,%.2f,%.2f\n",
                label, MODEL_NAME, wifiIsOn() ? 1 : 0, g_wifiSleep ? 1 : 0, dur_s,
                (unsigned long)a.n, a.sumV / a.n, iMean, iStd, a.maxI, pMean,
                (unsigned long)nInf, tInfUs, pMean * dur_s);
}

// Test blokujący: przez 'seconds' sekund albo bezczynność, albo inferencje jedna za drugą. Zwraca false, gdy przerwano komendą 'x'.
bool runTest(TestKind kind, uint32_t seconds, const char* label) {
  bool envWas = g_envEnabled;
  g_envEnabled = false;                 // AM2320 nie przeszkadza w teście
  g_modeTag = label;
  if (kind == TEST_INFER) loadInput((const float*)test_sample);
  Serial.printf("EVT,%lu,TEST_START,%s,%lu\n", (unsigned long)millis(), label, (unsigned long)seconds);

  // 1) odczekanie, żeby wygasły stany przejściowe (np. po włączeniu WiFi)
  uint32_t t0 = millis();
  while (millis() - t0 < SETTLE_MS) { serviceTelemetry(); vTaskDelay(1); }

  // 2) właściwy pomiar
  portENTER_CRITICAL(&g_accMux); g_accTest.reset(); g_testActive = true; portEXIT_CRITICAL(&g_accMux);
  uint32_t start = millis();
  uint32_t nInf = 0; double sumUs = 0.0;
  bool aborted = false;
  while (millis() - start < seconds * 1000UL) {
    if (kind == TEST_INFER) { sumUs += invokeTimed(); nInf++; }
    else { vTaskDelay(1); }             // procesor wolny -> zadanie bezczynności
    serviceTelemetry();
    while (Serial.available()) { if (Serial.read() == 'x') aborted = true; }
    if (aborted) break;
  }
  float dur = (millis() - start) / 1000.0f;
  portENTER_CRITICAL(&g_accMux); g_testActive = false; PowerAcc a = g_accTest; portEXIT_CRITICAL(&g_accMux);

  if (aborted) Serial.printf("EVT,%lu,TEST_ABORT,%s\n", (unsigned long)millis(), label);
  else printSum(label, a, dur, nInf, nInf ? sumUs / nInf : 0.0);
  g_modeTag = "IDS";
  g_envEnabled = envWas;
  return !aborted;
}

// Sekwencja: dla każdego powtórzenia OFF_IDLE, OFF_INFER, ON_IDLE
void runSequence(int reps, uint32_t seconds) {
  Serial.printf("EVT,%lu,SEQ_START,%d,%lu\n", (unsigned long)millis(), reps, (unsigned long)seconds);
  for (int r = 1; r <= reps; r++) {
    Serial.printf("# Powtorzenie %d/%d\n", r, reps);
    wifiOff();
    if (!runTest(TEST_IDLE, seconds, "OFF_IDLE")) break;
    if (!runTest(TEST_INFER, seconds, "OFF_INFER")) break;
    if (!wifiOn()) break;
    if (!runTest(TEST_IDLE, seconds, "ON_IDLE")) break;
  }
  if (g_wifiWanted && !wifiIsOn()) wifiOn();
  Serial.printf("EVT,%lu,SEQ_DONE\n", (unsigned long)millis());
}

// Test na żywo: IDS działa normalnie, a my tylko liczymy moc i okna
void startLiveTest(uint32_t seconds) {
  if (!wifiIsOn()) { Serial.println("EVT,0,BLAD: livetest wymaga WiFi (wifi on)"); return; }
  g_liveActive = true;
  g_liveDurMs = seconds * 1000UL;
  g_liveSettleEndMs = millis() + SETTLE_MS;
  g_liveStartMs = 0;
  g_modeTag = "LIVE";
  Serial.printf("EVT,%lu,TEST_START,LIVE,%lu\n", (unsigned long)millis(), (unsigned long)seconds);
}

void serviceLiveTest() {
  if (!g_liveActive) return;
  uint32_t now = millis();
  if (g_liveStartMs == 0) {
    if ((int32_t)(now - g_liveSettleEndMs) < 0) return;
    portENTER_CRITICAL(&g_accMux); g_accTest.reset(); g_testActive = true; portEXIT_CRITICAL(&g_accMux);
    g_liveStartMs = now; g_liveWindows = 0; g_liveSumUs = 0.0;
    return;
  }
  if (now - g_liveStartMs < g_liveDurMs) return;
  portENTER_CRITICAL(&g_accMux); g_testActive = false; PowerAcc a = g_accTest; portEXIT_CRITICAL(&g_accMux);
  float dur = (now - g_liveStartMs) / 1000.0f;
  printSum("LIVE", a, dur, g_liveWindows, g_liveWindows ? g_liveSumUs / g_liveWindows : 0.0);
  g_liveActive = false;
  g_modeTag = "IDS";
}

// IDS NA ŻYWO (TCP) — nieblokująco

void handleWindowLine(const String& line) {
  float feat[20];
  int idx = 0, start = 0;
  for (int i = 0; i <= (int)line.length() && idx < 20; i++) {
    if (i == (int)line.length() || line[i] == ',') {
      feat[idx++] = line.substring(start, i).toFloat();
      start = i + 1;
    }
  }
  if (idx != 20) return;                // niepełna linia — ignoruj
#if USE_CNN
  g_client.print("ERR,CNN wymaga sekwencji 32x10\n");
  return;
#else
  loadInput(feat);
  uint32_t us = invokeTimed();
  float conf;
  int cls = readOutput(&conf);
  bool alert = strcmp(class_names[cls], "Normal") != 0;
  g_windows++;
  if (alert) g_alerts++;
  if (g_liveActive && g_liveStartMs != 0) { g_liveWindows++; g_liveSumUs += us; }

  char msg[80];
  snprintf(msg, sizeof(msg), "PRED,%s,%.1f,%lu\n", class_names[cls], conf * 100.0f, (unsigned long)us);
  g_client.print(msg);
  Serial.printf("IDS,%lu,%s,%.1f,%lu,%s\n", (unsigned long)millis(), class_names[cls],
                conf * 100.0f, (unsigned long)us, alert ? "ALERT" : "-");
#endif
}

void serviceIds() {
  if (!wifiIsOn()) return;
  if (!g_client || !g_client.connected()) {
#if ESP_ARDUINO_VERSION_MAJOR >= 3
    WiFiClient c = g_server.accept();
#else
    WiFiClient c = g_server.available();
#endif
    if (c) {
      g_client = c;
      g_client.setNoDelay(true);
      g_tcpLine = "";
      Serial.printf("EVT,%lu,KLIENT_POLACZONY,%s\n", (unsigned long)millis(),
                    g_client.remoteIP().toString().c_str());
    }
    return;
  }
  int budget = 512;                     // nie siedź w pętli w nieskończoność
  while (g_client.available() && budget-- > 0) {
    char c = g_client.read();
    if (c == '\n') { handleWindowLine(g_tcpLine); g_tcpLine = ""; }
    else if (c != '\r') {
      g_tcpLine += c;
      if (g_tcpLine.length() > 400) g_tcpLine = "";
    }
  }
}


// SKANER I2C
void i2cScan() {
  if (xSemaphoreTake(g_i2cMutex, pdMS_TO_TICKS(500)) != pdTRUE) return;
  // AM2320 śpi i nie odpowiada na pierwsze wywołanie — budzimy go
  Wire.beginTransmission(0x5C); Wire.endTransmission();
  delay(2);
  Serial.print("# I2C:");
  int found = 0;
  for (uint8_t a = 1; a < 127; a++) {
    Wire.beginTransmission(a);
    if (Wire.endTransmission() == 0) { Serial.printf(" 0x%02X", a); found++; }
  }
  xSemaphoreGive(g_i2cMutex);
  Serial.printf("  (znaleziono %d; oczekiwane 0x40 INA219 i 0x5C AM2320)\n", found);
}


// KOMENDY
void printHelp() {
  Serial.println("# Komendy: help | status | scan | selftest | bench <n>");
  Serial.println("#   wifi on|off | sleep on|off | env on|off");
  Serial.println("#   test idle <s> [etykieta] | test infer <s> [etykieta]");
  Serial.println("#   seq <powtorzenia> <s> | livetest <s> | x (przerwij test)");
}

void printStatus() {
  Serial.printf("# FW %s, model %s, WiFi %s (%s), sleep %d, INA219 %s, AM2320 %s\n",
                FW_VERSION, MODEL_NAME, wifiIsOn() ? "ON" : "OFF",
                wifiIsOn() ? WiFi.localIP().toString().c_str() : "-",
                g_wifiSleep ? 1 : 0, g_inaOk ? "OK" : "BRAK", g_amOk ? "OK" : "BRAK");
  Serial.printf("# Okna IDS: %lu, alerty: %lu, ostatnio T=%.1f C RH=%.1f %%, wolny heap %u B\n",
                (unsigned long)g_windows, (unsigned long)g_alerts, g_lastT, g_lastRH,
                (unsigned)ESP.getFreeHeap());
}

void handleCommand(String cmd) {
  cmd.trim();
  if (cmd.length() == 0) return;
  char a[16] = {0}, lbl[24] = {0};
  unsigned long n1 = 0, n2 = 0;
  const char* s = cmd.c_str();

  if (cmd == "help") printHelp();
  else if (cmd == "status") printStatus();
  else if (cmd == "scan") i2cScan();
  else if (cmd == "selftest") selfTest();
  else if (sscanf(s, "bench %lu", &n1) == 1) bench((int)n1);
  else if (cmd == "wifi on") { g_wifiWanted = true; wifiOn(); }
  else if (cmd == "wifi off") { g_wifiWanted = false; wifiOff(); }
  else if (cmd == "sleep on" || cmd == "sleep off") {
    g_wifiSleep = (cmd == "sleep on");
    if (wifiIsOn()) WiFi.setSleep(g_wifiSleep);
    Serial.printf("EVT,%lu,WIFI_SLEEP,%d\n", (unsigned long)millis(), g_wifiSleep ? 1 : 0);
  }
  else if (cmd == "env on") g_envEnabled = true;
  else if (cmd == "env off") g_envEnabled = false;
  else if (sscanf(s, "test %15s %lu %23s", a, &n1, lbl) >= 2) {
    String kind(a);
    const char* label = lbl[0] ? lbl : nullptr;
    static char autoLabel[24];
    if (!label) {
      snprintf(autoLabel, sizeof(autoLabel), "%s_%s", wifiIsOn() ? "ON" : "OFF",
               kind == "infer" ? "INFER" : "IDLE");
      label = autoLabel;
    }
    static char keep[24];                // etykieta musi żyć dłużej niż ta funkcja
    strncpy(keep, label, sizeof(keep) - 1);
    if (kind == "idle") runTest(TEST_IDLE, n1, keep);
    else if (kind == "infer") runTest(TEST_INFER, n1, keep);
    else Serial.println("# Uzyj: test idle <s> albo test infer <s>");
  }
  else if (sscanf(s, "seq %lu %lu", &n1, &n2) == 2) runSequence((int)n1, n2);
  else if (sscanf(s, "livetest %lu", &n1) == 1) startLiveTest(n1);
  else { Serial.printf("# Nieznana komenda: %s (wpisz help)\n", s); }
}

void pollSerial() {
  while (Serial.available()) {
    char c = Serial.read();
    if (c == '\n' || c == '\r') {
      if (g_serialLine.length()) { handleCommand(g_serialLine); g_serialLine = ""; }
    } else if (g_serialLine.length() < 120) {
      g_serialLine += c;
    }
  }
}


// SETUP I LOOP
void setup() {
  Serial.begin(115200);
  delay(1500);
  Serial.printf("\n# ===== TinyML IDS + INA219 + AM2320, FW %s, model %s =====\n", FW_VERSION, MODEL_NAME);

  g_i2cMutex = xSemaphoreCreateMutex();
  Wire.begin(I2C_SDA, I2C_SCL);
  Wire.setClock(I2C_FREQ_HZ);

  // INA219: zakres 32 V / 1 A (PGA /8, ±320 mV na boczniku -> do 3,2 A, więc szczyty prądu przy nadawaniu WiFi nie przesterują pomiaru)
  if (g_ina.begin(&Wire)) {
    g_ina.setCalibration_32V_1A();
    Wire.setClock(I2C_FREQ_HZ);
    g_inaOk = true;
  } else {
    Serial.println("EVT,0,BLAD: brak INA219 pod 0x40 (sprawdz SDA/SCL/VCC)");
  }
  // AM2320: po włączeniu zasilania potrzebuje ok. 2 s na ustabilizowanie się, a pierwsze wybudzenie często się nie udaje. Dlatego czekamy i próbujemy kilka razy; jeśli dalej nic, serviceEnv() i tak próbuje co 2 s.
  g_am.begin();
  Wire.setClock(I2C_FREQ_HZ);
  while (millis() < 2500) delay(10);
  float t, rh;
  for (int k = 0; k < 3 && !g_amOk; k++) {
    if (readEnv(t, rh)) { g_amOk = true; g_lastT = t; g_lastRH = rh; }
    else delay(500);
  }
  if (!g_amOk) Serial.println("EVT,0,UWAGA: AM2320 nie odpowiada pod 0x5C (proba co 2 s, sprawdz SDA/SCL/VCC)");

  g_accReport.reset(); g_accTest.reset();
  xTaskCreatePinnedToCore(powerTask, "pwr", 4096, nullptr, 2, nullptr, 0);

  setupModel();
  selfTest();
  bench(1000);

  if (g_wifiWanted) wifiOn();
  printStatus();
  printHelp();
  Serial.println("# Gotowe. Uruchom na laptopie: python replay_sender.py <IP_ESP32>");
}

void loop() {
  pollSerial();
  serviceIds();
  serviceEnv();
  serviceLiveTest();
  serviceTelemetry();
  vTaskDelay(1);     // 1 ms przerwy: procesor może odpocząć
}
