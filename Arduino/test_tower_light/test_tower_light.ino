const int PIN_RED    = 12;
const int PIN_YELLOW = 13;
const int PIN_GREEN  = 14;
const int PIN_BUZZER = 15;

const int RELAY_ON  = LOW;
const int RELAY_OFF = HIGH;

void setup() {
  pinMode(PIN_RED,    OUTPUT);
  pinMode(PIN_YELLOW, OUTPUT);
  pinMode(PIN_GREEN,  OUTPUT);
  pinMode(PIN_BUZZER, OUTPUT);

  digitalWrite(PIN_BUZZER, RELAY_OFF);
  digitalWrite(PIN_RED,    RELAY_OFF);
  digitalWrite(PIN_YELLOW, RELAY_OFF);
  digitalWrite(PIN_GREEN,  RELAY_OFF);
}

void loop() {
  digitalWrite(PIN_RED, RELAY_ON);
  digitalWrite(PIN_YELLOW, RELAY_OFF);
  digitalWrite(PIN_GREEN, RELAY_OFF);
  delay(1000);

  digitalWrite(PIN_RED, RELAY_OFF);
  digitalWrite(PIN_YELLOW, RELAY_ON);
  digitalWrite(PIN_GREEN, RELAY_OFF);
  delay(1000);

  digitalWrite(PIN_RED, RELAY_OFF);
  digitalWrite(PIN_YELLOW, RELAY_OFF);
  digitalWrite(PIN_GREEN, RELAY_ON);
  delay(1000);
}
