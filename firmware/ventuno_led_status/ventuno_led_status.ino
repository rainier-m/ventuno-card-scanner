/*
 * Ventuno Q Card Scanner - Onboard LED Matrix & RGB Status Controller
 *
 * Target: Arduino VENTUNO Q (ABX00181, STM32H5F5 MCU)
 * Uses:
 *   - Onboard 8x13 Blue LED Matrix (Arduino_LED_Matrix.h, 3-bit grayscale)
 *   - 4x Onboard Active-Low RGB LEDs (LED1..LED4, software-PWM for true Orange)
 *   - Arduino RouterBridge (MessagePack-RPC from Linux Python card-scanner)
 *
 * Exposed RPC methods:
 *   - led_frame_flash()      : Brief full-panel flash -> 4 blue corner brackets
 *   - led_progress(int pct)  : Left-to-right column progress fill (0..100%)
 *   - led_result(int status) : 1 = All Green + Checkmark, 2 = All Orange + '!', 0 = Idle
 *   - led_idle()             : Clear matrix & RGB LEDs to quiet idle
 */

#include <Arduino_LED_Matrix.h>
#include <Arduino_RouterBridge.h>

static const uint8_t MATRIX_ROWS = 8;
static const uint8_t MATRIX_COLS = 13;
static const uint8_t MATRIX_PIXELS = MATRIX_ROWS * MATRIX_COLS;  // 104
static const unsigned long FLASH_DURATION_MS = 130;

Arduino_LED_Matrix matrix;
uint8_t frameBuf[MATRIX_PIXELS];

struct RgbPins {
  int r;
  int g;
  int b;
};

static const RgbPins RGB_LEDS[] = {
#ifdef LED1_R
  { LED1_R, LED1_G, LED1_B },
#endif
#ifdef LED2_R
  { LED2_R, LED2_G, LED2_B },
#endif
#ifdef LED3_R
  { LED3_R, LED3_G, LED3_B },
#endif
#ifdef LED4_R
  { LED4_R, LED4_G, LED4_B },
#endif
};
static const size_t NUM_RGB_LEDS = sizeof(RGB_LEDS) / sizeof(RGB_LEDS[0]);

struct RgbColor {
  uint8_t r;  // 0..100 duty cycle %
  uint8_t g;
  uint8_t b;
};

RgbColor ledTargets[4] = {
  { 0, 0, 0 },
  { 0, 0, 0 },
  { 0, 0, 0 },
  { 0, 0, 0 },
};

enum DisplayMode {
  MODE_IDLE = 0,
  MODE_FRAME_FLASH = 1,
  MODE_FRAME_CORNERS = 2,
  MODE_PROGRESS = 3,
  MODE_SUCCESS = 4,
  MODE_REVIEW = 5,
};

volatile DisplayMode currentMode = MODE_IDLE;
unsigned long flashStartedAtMs = 0;

// 8x13 Blue Corner Framing Brackets (L-corners in all 4 corners)
static const uint8_t FRAME_CORNERS[MATRIX_PIXELS] = {
  7, 7, 0, 0, 0, 0, 0, 0, 0, 0, 0, 7, 7,
  7, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 7,
  0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
  0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
  0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
  0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
  7, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 7,
  7, 7, 0, 0, 0, 0, 0, 0, 0, 0, 0, 7, 7,
};

// 8x13 Checkmark icon (Matched / Auto-Accepted)
static const uint8_t FRAME_CHECKMARK[MATRIX_PIXELS] = {
  0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
  0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 7, 0, 0,
  0, 0, 0, 0, 0, 0, 0, 0, 0, 7, 7, 0, 0,
  0, 0, 7, 0, 0, 0, 0, 0, 7, 7, 0, 0, 0,
  0, 0, 7, 7, 0, 0, 0, 7, 7, 0, 0, 0, 0,
  0, 0, 0, 7, 7, 0, 7, 7, 0, 0, 0, 0, 0,
  0, 0, 0, 0, 7, 7, 7, 0, 0, 0, 0, 0, 0,
  0, 0, 0, 0, 0, 7, 0, 0, 0, 0, 0, 0, 0,
};

// 8x13 Review Alert ('!') icon (Needs Review)
static const uint8_t FRAME_REVIEW[MATRIX_PIXELS] = {
  0, 0, 0, 0, 0, 7, 7, 7, 0, 0, 0, 0, 0,
  0, 0, 0, 0, 0, 7, 7, 7, 0, 0, 0, 0, 0,
  0, 0, 0, 0, 0, 7, 7, 7, 0, 0, 0, 0, 0,
  0, 0, 0, 0, 0, 0, 7, 0, 0, 0, 0, 0, 0,
  0, 0, 0, 0, 0, 0, 7, 0, 0, 0, 0, 0, 0,
  0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
  0, 0, 0, 0, 0, 7, 7, 7, 0, 0, 0, 0, 0,
  0, 0, 0, 0, 0, 7, 7, 7, 0, 0, 0, 0, 0,
};

static void setAllRgb(uint8_t r, uint8_t g, uint8_t b) {
  for (size_t i = 0; i < 4; ++i) {
    ledTargets[i].r = r;
    ledTargets[i].g = g;
    ledTargets[i].b = b;
  }
}

static void drawSolid(uint8_t level) {
  for (uint8_t i = 0; i < MATRIX_PIXELS; ++i) {
    frameBuf[i] = level;
  }
  matrix.draw(frameBuf);
}

static void drawPattern(const uint8_t *pattern) {
  for (uint8_t i = 0; i < MATRIX_PIXELS; ++i) {
    frameBuf[i] = pattern[i];
  }
  matrix.draw(frameBuf);
}

static void drawProgressBar(int pct) {
  if (pct < 0) pct = 0;
  if (pct > 100) pct = 100;

  // 13 columns x 7 grayscale steps = 91 smooth sub-steps across the matrix
  int scaled = (pct * (MATRIX_COLS * 7) + 50) / 100;
  int fullCols = scaled / 7;
  int partialLevel = scaled % 7;

  for (uint8_t row = 0; row < MATRIX_ROWS; ++row) {
    for (uint8_t col = 0; col < MATRIX_COLS; ++col) {
      uint8_t val = 0;
      if (col < fullCols) {
        val = 7;
      } else if (col == fullCols && partialLevel > 0) {
        val = (uint8_t)partialLevel;
      }
      frameBuf[row * MATRIX_COLS + col] = val;
    }
  }
  matrix.draw(frameBuf);

  // Fill the 4 RGB LEDs progressively in cool blue/cyan during scan processing
  int litCount = (pct * 4 + 24) / 100;
  if (pct > 0 && litCount < 1) litCount = 1;
  if (litCount > 4) litCount = 4;
  for (int i = 0; i < 4; ++i) {
    if (i < litCount) {
      ledTargets[i] = { 0, 35, 100 };  // Cyan-blue active fill
    } else {
      ledTargets[i] = { 0, 0, 12 };    // Subtle dim blue standby
    }
  }
}

// Fast non-blocking software PWM for active-low RGB LEDs (renders rich Orange accurately)
static void updateRgbSoftwarePwm() {
  static uint8_t pwmTick = 0;
  static unsigned long lastUs = 0;
  unsigned long nowUs = micros();
  if (nowUs - lastUs < 50) {
    return;  // ~20 kHz tick -> ~200 Hz 100-step PWM (zero flicker)
  }
  lastUs = nowUs;
  pwmTick = (pwmTick + 1) % 100;

  for (size_t i = 0; i < NUM_RGB_LEDS && i < 4; ++i) {
    digitalWrite(RGB_LEDS[i].r, (pwmTick < ledTargets[i].r) ? LOW : HIGH);
    digitalWrite(RGB_LEDS[i].g, (pwmTick < ledTargets[i].g) ? LOW : HIGH);
    digitalWrite(RGB_LEDS[i].b, (pwmTick < ledTargets[i].b) ? LOW : HIGH);
  }
}

// --- RPC Handlers exposed to Linux Python card-scanner via arduino-router ---

bool led_frame_flash() {
  currentMode = MODE_FRAME_FLASH;
  flashStartedAtMs = millis();
  drawSolid(7);                  // Crisp full-panel blue shutter flash
  setAllRgb(100, 100, 100);      // Brief white flash on the 4 RGB LEDs
  return true;
}

bool led_progress(int pct) {
  currentMode = MODE_PROGRESS;
  drawProgressBar(pct);
  return true;
}

bool led_result(int status) {
  if (status == 1) {
    // Successfully matched -> All 4 RGB LEDs solid GREEN + Checkmark on matrix
    currentMode = MODE_SUCCESS;
    drawPattern(FRAME_CHECKMARK);
    setAllRgb(0, 100, 0);
  } else if (status == 2) {
    // Needs Review -> All 4 RGB LEDs solid ORANGE + '!' Review icon on matrix
    currentMode = MODE_REVIEW;
    drawPattern(FRAME_REVIEW);
    setAllRgb(100, 28, 0);  // True warm orange via PWM
  } else {
    currentMode = MODE_IDLE;
    drawSolid(0);
    setAllRgb(0, 0, 0);
  }
  return true;
}

bool led_idle() {
  return led_result(0);
}

void setup() {
  for (size_t i = 0; i < NUM_RGB_LEDS; ++i) {
    pinMode(RGB_LEDS[i].r, OUTPUT);
    pinMode(RGB_LEDS[i].g, OUTPUT);
    pinMode(RGB_LEDS[i].b, OUTPUT);
    digitalWrite(RGB_LEDS[i].r, HIGH);  // Active-low OFF
    digitalWrite(RGB_LEDS[i].g, HIGH);
    digitalWrite(RGB_LEDS[i].b, HIGH);
  }

  matrix.begin();
  matrix.setGrayscaleBits(3);  // 0..7 grayscale brightness levels
  drawSolid(0);

  Bridge.begin();
  Bridge.provide("led_frame_flash", led_frame_flash);
  Bridge.provide("led_progress", led_progress);
  Bridge.provide("led_result", led_result);
  Bridge.provide("led_idle", led_idle);
}

void loop() {
  if (currentMode == MODE_FRAME_FLASH && (millis() - flashStartedAtMs) >= FLASH_DURATION_MS) {
    currentMode = MODE_FRAME_CORNERS;
    drawPattern(FRAME_CORNERS);  // Blue LEDs in the 4 corners of the 8x13 matrix
    setAllRgb(0, 25, 100);       // Soft blue framing indicator on RGB LEDs
  }
  updateRgbSoftwarePwm();
}
