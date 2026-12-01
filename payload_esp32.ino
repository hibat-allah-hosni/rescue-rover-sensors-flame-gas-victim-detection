// Equipe 5 - Charge utile Writer : ESP32 (version corrigee)
//
// Capteur gaz    : AO -> GPIO34 (via diviseur de tension, max 3.3 V)
// Capteur flamme : DO -> GPIO25
// Servo          : signal -> GPIO18 (alimentation 5 V separee, GND commun)
//
// SIMULATION 1 : pour Cirkit (servo pilote a la main, aucune bibliotheque)
// SIMULATION 0 : vraie carte (PWM materiel LEDC, le servo reste maintenu)

#define SIMULATION 0
#define DEBUG_LINES 0   // 1 : affiche des lignes de debug (commencent par '#')

const int PIN_GAS   = 34;
const int PIN_FLAME = 25;
const int PIN_SERVO = 18;

// ---------- Reglages ----------
const bool FLAME_ACTIVE_LOW = true;
#if SIMULATION
const unsigned long WARMUP_MS = 5000;
const bool AUTO_TEST = true;
#else
const unsigned long WARMUP_MS = 60000;   // chauffe reelle du capteur MQ
const bool AUTO_TEST = false;            // pas de largages au demarrage
#endif
const int GAS_DELTA = 400;
const unsigned long COOLDOWN_MS = 3000;

const int SERVO_CLOSED = 0;
const int SERVO_OPEN   = 90;
const unsigned long GATE_OPEN_MS = 400;
const int BEACONS_INIT = 5;
int beaconsLeft = BEACONS_INIT;

// ---------- Servo ----------
const int SERVO_FREQ = 50;
const int SERVO_RES  = 14;
const int SERVO_CH   = 0;   // utilise seulement avec l'ancien core ESP32 (2.x)

int angleToUs(int angle) {
  return 500 + (long)angle * 1900 / 180;   // 500..2400 us
}

void servoInit() {
#if !SIMULATION
  #if ESP_ARDUINO_VERSION_MAJOR >= 3
    ledcAttach(PIN_SERVO, SERVO_FREQ, SERVO_RES);
  #else
    ledcSetup(SERVO_CH, SERVO_FREQ, SERVO_RES);
    ledcAttachPin(PIN_SERVO, SERVO_CH);
  #endif
#endif
}

// Deplace le servo puis attend holdMs. En mode reel, le signal PWM reste
// actif apres l'appel : la porte est maintenue dans sa position.
void servoMove(int angle, unsigned long holdMs) {
  int pulseUs = angleToUs(angle);
#if SIMULATION
  unsigned long t0 = millis();
  while (millis() - t0 < holdMs) {
    digitalWrite(PIN_SERVO, HIGH);
    delayMicroseconds(pulseUs);
    digitalWrite(PIN_SERVO, LOW);
    delay(18);
  }
#else
  uint32_t duty = (uint32_t)pulseUs * (1UL << SERVO_RES) / 20000UL;
  #if ESP_ARDUINO_VERSION_MAJOR >= 3
    ledcWrite(PIN_SERVO, duty);
  #else
    ledcWrite(SERVO_CH, duty);
  #endif
  delay(holdMs);
#endif
}

// ---------- Etat ----------
unsigned long bootMs, lastGas = 0, lastFire = 0, lastPrint = 0;
bool gasReady = false;
int gasBase = 0;
String rx = "";

// Memoire des derniers id (anti-doublon)
const int ID_HISTORY = 8;
String usedIds[ID_HISTORY];
int usedCount = 0, usedNext = 0;

bool idUsed(const String &id) {
  for (int i = 0; i < usedCount; i++) if (usedIds[i] == id) return true;
  return false;
}

void rememberId(const String &id) {
  usedIds[usedNext] = id;
  usedNext = (usedNext + 1) % ID_HISTORY;
  if (usedCount < ID_HISTORY) usedCount++;
}

void clearIds() {
  for (int i = 0; i < ID_HISTORY; i++) usedIds[i] = "";
  usedCount = 0;
  usedNext = 0;
}

// id valide : 1 a 32 caracteres, sans guillemet ni antislash
bool validId(const String &id) {
  if (id.length() < 1 || id.length() > 32) return false;
  for (unsigned int i = 0; i < id.length(); i++) {
    char c = id[i];
    if (c == '"' || c == '\\' || c < 32) return false;
  }
  return true;
}

void sendError(const String &reason) {
  Serial.print("{\"type\":\"error\",\"reason\":\"");
  Serial.print(reason);
  Serial.println("\"}");
}

// ---------- Capteurs ----------
int readGas() {
  long s = 0;
  for (int i = 0; i < 16; i++) s += analogRead(PIN_GAS);
  return s / 16;
}

// ---------- Largage ----------
void dropBeacon(const String &id) {
  if (!validId(id)) {
    sendError("bad_id");
    return;
  }
  if (idUsed(id)) {                      // commande rejouee : pas de second largage
    Serial.print("{\"type\":\"drop_result\",\"id\":\"");
    Serial.print(id);
    Serial.print("\",\"ok\":true,\"duplicate\":true,\"left\":");
    Serial.print(beaconsLeft);
    Serial.println("}");
    return;
  }
  if (beaconsLeft <= 0) {
    Serial.print("{\"type\":\"drop_result\",\"id\":\"");
    Serial.print(id);
    Serial.println("\",\"ok\":false,\"left\":0,\"reason\":\"empty\"}");
    return;
  }
  servoMove(SERVO_OPEN, GATE_OPEN_MS);
  servoMove(SERVO_CLOSED, 300);
  beaconsLeft--;
  rememberId(id);
  Serial.print("{\"type\":\"drop_result\",\"id\":\"");
  Serial.print(id);
  Serial.print("\",\"ok\":true,\"left\":");
  Serial.print(beaconsLeft);
  Serial.println("}");
}

void handleCommand(String line) {
  line.trim();
  if (line.length() == 0) return;
  if (line.startsWith("DROP ")) {
    String id = line.substring(5);
    id.trim();
    dropBeacon(id);
  } else if (line == "DROP") {
    sendError("missing_id");
  } else if (line == "STATUS") {
    Serial.print("{\"type\":\"status\",\"left\":");
    Serial.print(beaconsLeft);
    Serial.print(",\"gas_ready\":");
    Serial.print(gasReady ? "true" : "false");
    Serial.println("}");
  } else if (line.startsWith("RESET ")) {
    int n = line.substring(6).toInt();
    if (n < 0 || n > 20) {
      sendError("bad_value");
      return;
    }
    beaconsLeft = n;
    clearIds();
    Serial.print("{\"type\":\"status\",\"reset\":true,\"left\":");
    Serial.print(beaconsLeft);
    Serial.println("}");
  } else {
    sendError("unknown_command");
  }
}

void setup() {
  Serial.begin(115200);
  pinMode(PIN_FLAME, INPUT);
  pinMode(PIN_GAS, INPUT);
#if SIMULATION
  pinMode(PIN_SERVO, OUTPUT);
#endif
  analogSetPinAttenuation(PIN_GAS, ADC_11db);   // plage 0..~3.3 V
  servoInit();
  servoMove(SERVO_CLOSED, 500);
  bootMs = millis();
#if DEBUG_LINES
  Serial.println("# Demarrage charge utile equipe 5");
#endif

  if (AUTO_TEST) {
    for (int i = 1; i <= 3; i++) {
      dropBeacon("test-" + String(i));
      delay(500);
    }
    beaconsLeft = BEACONS_INIT;   // on rend les balises apres le test
    clearIds();
  }
}

void loop() {
  // --- Gaz : chauffe puis reference en air propre ---
  if (!gasReady) {
    if (millis() - bootMs >= WARMUP_MS) {
      long s = 0;
      for (int i = 0; i < 30; i++) { s += readGas(); delay(20); }
      gasBase = s / 30;
      gasReady = true;
      Serial.print("{\"type\":\"gas_ready\",\"baseline\":");
      Serial.print(gasBase);
      Serial.println("}");
    }
  } else {
    int v = readGas();
    if (v - gasBase > GAS_DELTA && millis() - lastGas > COOLDOWN_MS) {
      lastGas = millis();
      Serial.print("{\"type\":\"gas\",\"value\":");
      Serial.print(v);
      Serial.print(",\"baseline\":");
      Serial.print(gasBase);
      Serial.println("}");
    }
  }

  // --- Flamme ---
  int raw = digitalRead(PIN_FLAME);
  bool fire = FLAME_ACTIVE_LOW ? (raw == LOW) : (raw == HIGH);
  if (fire && millis() - lastFire > COOLDOWN_MS) {
    lastFire = millis();
    Serial.println("{\"type\":\"fire\",\"value\":1}");
  }

  // --- Commandes recues sur le port serie ---
  while (Serial.available()) {
    char c = Serial.read();
    if (c == '\n') {
      handleCommand(rx);
      rx = "";
    } else if (c != '\r') {
      if (rx.length() < 64) rx += c;
    }
  }

#if DEBUG_LINES
  if (millis() - lastPrint > 1000) {
    lastPrint = millis();
    Serial.print("# gaz=");
    Serial.print(readGas());
    Serial.print(" flamme=");
    Serial.print(digitalRead(PIN_FLAME));
    Serial.print(" balises=");
    Serial.println(beaconsLeft);
  }
#endif
  delay(10);
}
