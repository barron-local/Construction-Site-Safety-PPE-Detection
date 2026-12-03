#include <Servo.h>

const bool USE_TOWER_LIGHT = true;
const bool USE_SERVO_GATE  = true;

const int PIN_RED     = 12;
const int PIN_YELLOW  = 13;
const int PIN_GREEN   = 14;
const int PIN_BUZZER  = 15;
const int PIN_SERVO   = 4;

const int GATE_CLOSE_ANGLE = 40;
const int GATE_OPEN_ANGLE  = 140;

const int RELAY_ON  = HIGH;
const int RELAY_OFF = LOW;

Servo gateServo;
unsigned long buzzerOffAt = 0;
bool buzzerActive = false;

bool gateIsOpen = false;
bool servoMoving = false;
unsigned long servoDetachAt = 0;
unsigned long lastGateMoveAt = 0;
const unsigned long GATE_COOLDOWN_MS = 1000;

void setBuzzer(bool on, unsigned long durationMs = 2000) {
  digitalWrite(PIN_BUZZER, on ? RELAY_ON : RELAY_OFF);
  buzzerActive = on;
  if (on) {
    buzzerOffAt = millis() + durationMs;
  }
}

void setLights(bool red, bool yellow, bool green) {
  if (!USE_TOWER_LIGHT) return;
  digitalWrite(PIN_RED,    red    ? RELAY_ON : RELAY_OFF);
  digitalWrite(PIN_YELLOW, yellow ? RELAY_ON : RELAY_OFF);
  digitalWrite(PIN_GREEN,  green  ? RELAY_ON : RELAY_OFF);
}

void setGate(bool open, bool force = false) {
  if (!USE_SERVO_GATE) return;
  if (!force && open == gateIsOpen) return;
  unsigned long now = millis();
  if (!force && (now - lastGateMoveAt) < GATE_COOLDOWN_MS) return;

  gateIsOpen = open;
  lastGateMoveAt = now;

  if (!gateServo.attached()) {
    gateServo.attach(PIN_SERVO, 600, 2400);
  }
  gateServo.write(open ? GATE_OPEN_ANGLE : GATE_CLOSE_ANGLE);
  servoMoving = true;
  servoDetachAt = now + 650;
}

void setup() {
  pinMode(PIN_GREEN,  OUTPUT);
  pinMode(PIN_YELLOW, OUTPUT);
  pinMode(PIN_RED,    OUTPUT);
  pinMode(PIN_BUZZER, OUTPUT);

  digitalWrite(PIN_GREEN,  RELAY_OFF);
  digitalWrite(PIN_YELLOW, RELAY_OFF);
  digitalWrite(PIN_RED,    RELAY_OFF);
  digitalWrite(PIN_BUZZER, RELAY_OFF);

  if (USE_SERVO_GATE) {
    setGate(false, true);
  }

  setLights(false, true, false);

  Serial.begin(115200);
}

void loop() {
  if (buzzerActive && (long)(millis() - buzzerOffAt) >= 0) {
    setBuzzer(false);
  }

  if (servoMoving && (long)(millis() - servoDetachAt) >= 0) {
    gateServo.detach();
    servoMoving = false;
  }

  if (Serial.available()) {
    char cmd = Serial.read();

    if (cmd == '1') {
      setLights(false, false, true);
      setBuzzer(true, 250);
      setGate(true);
    }
    else if (cmd == '0') {
      setLights(true, false, false);
      setBuzzer(true, 2000);
      setGate(false);
    }
    else if (cmd == '2') {
      setLights(false, true, false);
      setBuzzer(false);
      setGate(false);
    }
  }
}
