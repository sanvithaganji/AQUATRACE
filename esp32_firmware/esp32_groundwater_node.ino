/*
 * ==============================================================================
 * AQUATRACE — Three-Chamber Prototype Node Firmware (ESP32 DevKit V1)
 *
 * Provisional logical GPIO assignments (verify breakout ratings & dividers):
 *   - W1 HC-SR04: TRIG=25, ECHO=34 (5V->3.3V resistor divider required)
 *   - W2 HC-SR04: TRIG=26, ECHO=35 (5V->3.3V resistor divider required)
 *   - W3 HC-SR04: TRIG=27, ECHO=32 (5V->3.3V resistor divider required)
 *   - I2C (VL53L1X + verified current monitor): SDA=21, SCL=22
 *   - DS18B20 air temp: GPIO 33 (4.7k pull-up to 3.3V)
 *   - Pump relay: GPIO 23 (boot-safe OFF; hardware float switch cutoff required)
 *
 * Emits canonical schema_version "1.0" JSON over Wi-Fi HTTP POST AND USB Serial.
 * ==============================================================================
 */

#include <WiFi.h>
#include <HTTPClient.h>
#include <Wire.h>

const char* WIFI_SSID     = "YOUR_WIFI_SSID";
const char* WIFI_PASSWORD = "YOUR_WIFI_PASSWORD";
const char* SERVER_URL    = "http://192.168.1.100:5050/api/telemetry";
const char* NODE_ID       = "AQUATRACE-01";
const char* RUN_ID        = "HW-0001";

const int W1_TRIG = 25, W1_ECHO = 34;
const int W2_TRIG = 26, W2_ECHO = 35;
const int W3_TRIG = 27, W3_ECHO = 32;
const int PIN_RELAY = 23;

bool pumpCommandedOn = false;
unsigned long seqCounter = 0;
unsigned long runStartMs = 0;
unsigned long lastSampleMs = 0;
const unsigned long SAMPLE_INTERVAL_MS = 1000;

float readUltrasonicCm(int trigPin, int echoPin, bool &validOut) {
  digitalWrite(trigPin, LOW);
  delayMicroseconds(2);
  digitalWrite(trigPin, HIGH);
  delayMicroseconds(10);
  digitalWrite(trigPin, LOW);
  long duration = pulseIn(echoPin, HIGH, 25000);
  if (duration <= 0) {
    validOut = false;
    return -1.0;
  }
  float dist = (duration * 0.0343f) / 2.0f;
  validOut = (dist >= 2.0f && dist <= 100.0f);
  return dist;
}

void setup() {
  Serial.begin(115200);
  pinMode(W1_TRIG, OUTPUT); pinMode(W1_ECHO, INPUT);
  pinMode(W2_TRIG, OUTPUT); pinMode(W2_ECHO, INPUT);
  pinMode(W3_TRIG, OUTPUT); pinMode(W3_ECHO, INPUT);
  pinMode(PIN_RELAY, OUTPUT);
  digitalWrite(PIN_RELAY, LOW); // Boot-safe OFF

  Wire.begin(21, 22);
  WiFi.begin(WIFI_SSID, WIFI_PASSWORD);
  runStartMs = millis();
}

void loop() {
  unsigned long now = millis();
  if (now - lastSampleMs < SAMPLE_INTERVAL_MS) return;
  lastSampleMs = now;

  bool v1 = false, v2 = false, v3 = false;
  float d1 = readUltrasonicCm(W1_TRIG, W1_ECHO, v1);
  delay(25); // Sequential triggering to avoid acoustic cross-talk
  float d2 = readUltrasonicCm(W2_TRIG, W2_ECHO, v2);
  delay(25);
  float d3 = readUltrasonicCm(W3_TRIG, W3_ECHO, v3);

  unsigned long elapsedMs = now - runStartMs;
  String json = "{";
  json += "\"schema_version\":\"1.0\",";
  json += "\"source\":\"esp32_wifi\",";
  json += "\"node_id\":\"" + String(NODE_ID) + "\",";
  json += "\"run_id\":\"" + String(RUN_ID) + "\",";
  json += "\"sequence\":" + String(seqCounter++) + ",";
  json += "\"elapsed_ms\":" + String(elapsedMs) + ",";
  json += "\"w1_distance_cm\":" + (v1 ? String(d1, 2) : "null") + ",";
  json += "\"w2_distance_cm\":" + (v2 ? String(d2, 2) : "null") + ",";
  json += "\"w3_distance_cm\":" + (v3 ? String(d3, 2) : "null") + ",";
  json += "\"pump_commanded_on\":" + String(pumpCommandedOn ? "true" : "false") + ",";
  json += "\"sensor_valid\":{";
  json += "\"w1_ultrasonic\":" + String(v1 ? "true" : "false") + ",";
  json += "\"w2_ultrasonic\":" + String(v2 ? "true" : "false") + ",";
  json += "\"w3_ultrasonic\":" + String(v3 ? "true" : "false") + "}";
  json += "}";

  // Always emit USB serial JSON line as offline backup
  Serial.println(json);

  if (WiFi.status() == WL_CONNECTED) {
    HTTPClient http;
    http.begin(SERVER_URL);
    http.addHeader("Content-Type", "application/json");
    http.POST(json);
    http.end();
  }
}
