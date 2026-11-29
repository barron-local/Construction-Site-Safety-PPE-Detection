#include <Servo.h>

// ============================================================================
// [ส่วนตั้งค่าผู้ใช้] ปรับแต่งทุกอย่างได้ที่ส่วนนี้
// ============================================================================

// 1. สวิตช์ เปิด/ปิด อุปกรณ์ (true = ใช้งาน, false = ปิดใช้งาน)
const bool USE_TOWER_LIGHT = true;
const bool USE_SERVO_GATE  = true;

// 2. ตั้งค่าขา Pin ที่เชื่อมต่อกับ Arduino
const int PIN_GREEN   = 4;   // รีเลย์ไฟสีเขียว
const int PIN_YELLOW  = 5;   // รีเลย์ไฟสีเหลือง
const int PIN_RED     = 6;   // รีเลย์ไฟสีแดง
const int PIN_SERVO   = 9;   // ขาสัญญาณ Servo (ไม้กั้น)

// 3. กำหนดองศาไม้กั้น (Servo 180 องศา)
const int GATE_CLOSE_ANGLE = 0;    // องศาตอนปิดไม้กั้น
const int GATE_OPEN_ANGLE  = 90;   // องศาตอนเปิดไม้กั้น

// 4. ชนิดของบอร์ดรีเลย์ (ปกติส่วนใหญ่เป็นแบบ Active LOW)
// หากรีเลย์ทำงานกลับด้าน ให้สลับค่า LOW กับ HIGH
const int RELAY_ON  = LOW;
const int RELAY_OFF = HIGH;

// ============================================================================
// [ระบบการทำงาน] ไม่จำเป็นต้องแก้ไขส่วนนี้
// ============================================================================

Servo gateServo;

// ฟังก์ชันคุมไฟ Tower Light 3 สี
void setLights(bool red, bool yellow, bool green) {
  if (!USE_TOWER_LIGHT) return;
  digitalWrite(PIN_RED,    red    ? RELAY_ON : RELAY_OFF);
  digitalWrite(PIN_YELLOW, yellow ? RELAY_ON : RELAY_OFF);
  digitalWrite(PIN_GREEN,  green  ? RELAY_ON : RELAY_OFF);
}

// ฟังก์ชันคุมไม้กั้น
void setGate(bool open) {
  if (!USE_SERVO_GATE) return;
  gateServo.write(open ? GATE_OPEN_ANGLE : GATE_CLOSE_ANGLE);
}

void setup() {
  // ตั้งค่าขาไฟ
  pinMode(PIN_GREEN,  OUTPUT);
  pinMode(PIN_YELLOW, OUTPUT);
  pinMode(PIN_RED,    OUTPUT);

  // ปิดไฟทุกดวงเริ่มต้น
  digitalWrite(PIN_GREEN,  RELAY_OFF);
  digitalWrite(PIN_YELLOW, RELAY_OFF);
  digitalWrite(PIN_RED,    RELAY_OFF);

  // ตั้งค่า Servo
  if (USE_SERVO_GATE) {
    gateServo.attach(PIN_SERVO);
    setGate(false); // เริ่มต้นสั่งปิดไม้กั้น
  }

  // สถานะเริ่มต้น: ไฟสีเหลืองติด (Standby)
  setLights(false, true, false);

  Serial.begin(115200);
}

void loop() {
  if (Serial.available()) {
    char cmd = Serial.read();

    if (cmd == '1') {
      // ผ่าน (PASS): ไฟเขียวติด + เปิดไม้กั้น
      setLights(false, false, true);
      setGate(true);
    } 
    else if (cmd == '0') {
      // ไม่ผ่าน (FAIL): ไฟแดงติด + ปิดไม้กั้น
      setLights(true, false, false);
      setGate(false);
    } 
    else if (cmd == '2') {
      // รอตรวจ (STANDBY): ไฟเหลืองติด + ปิดไม้กั้น
      setLights(false, true, false);
      setGate(false);
    }
  }
}
