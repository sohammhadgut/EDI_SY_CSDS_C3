#include <Wire.h>
#include <Adafruit_INA219.h>
#include <Servo.h>

// =====================================================
// 1. PIN CONFIGURATION
// =====================================================

const int LDR_LEFT_PIN  = A0;
const int LDR_RIGHT_PIN = A1;
const int LDR_FIXED_PIN = A2;

const int SERVO_PIN = 10;

// =====================================================
// 2. SERVO CONFIGURATION
// =====================================================

Servo trackerServo;

int servoAngle = 90;

const int MIN_SERVO_ANGLE = 5;
const int MAX_SERVO_ANGLE = 175;

const int SERVO_STEP = 1;
const int LDR_THRESHOLD = 25;

const unsigned long SERVO_MOVE_INTERVAL = 1000;

unsigned long lastServoMoveTime = 0;

// Set true if the servo tracks in the wrong direction.
const bool REVERSE_DIRECTION = false;

// =====================================================
// 3. LDR CONFIGURATION
// =====================================================

const int NUMBER_OF_READINGS = 5;

// =====================================================
// 4. INA219 CONFIGURATION
// =====================================================

// Fixed solar panel: address 0x40
Adafruit_INA219 ina219Fixed(0x40);

// Tracking solar panel: address 0x41
Adafruit_INA219 ina219Tracked(0x41);

bool fixedINA219Available = false;
bool trackedINA219Available = false;

// =====================================================
// 5. SERIAL LOGGING CONFIGURATION
// =====================================================

const unsigned long LOG_INTERVAL = 2000;

unsigned long lastLogTime = 0;

// =====================================================
// 6. READ AVERAGE LDR VALUE
// =====================================================

int readAverageLDR(int pin)
{
    long total = 0;

    for (int i = 0; i < NUMBER_OF_READINGS; i++)
    {
        total += analogRead(pin);
        delay(5);
    }

    return total / NUMBER_OF_READINGS;
}

// =====================================================
// 7. SETUP
// =====================================================

void setup()
{
    Serial.begin(9600);

    // Initialize servo at the centre position.
    trackerServo.attach(SERVO_PIN);
    servoAngle = 90;
    trackerServo.write(servoAngle);

    delay(1000);

    // Initialize I2C communication.
    Wire.begin();

    // Initialize fixed-panel INA219.
    fixedINA219Available = ina219Fixed.begin();

    // Initialize tracked-panel INA219.
    trackedINA219Available = ina219Tracked.begin();

    // Configure current/voltage measurement.
    if (fixedINA219Available)
    {
        ina219Fixed.setCalibration_16V_400mA();
    }

    if (trackedINA219Available)
    {
        ina219Tracked.setCalibration_16V_400mA();
    }

    // Print startup status.
    Serial.println("SOLAR_PANEL_DATA_LOGGER");

    Serial.print("Fixed INA219: ");
    Serial.println(fixedINA219Available ? "OK" : "ERROR");

    Serial.print("Tracked INA219: ");
    Serial.println(trackedINA219Available ? "OK" : "ERROR");

    // CSV header expected by the Python panel logger.
    Serial.println(
        "millis_ms,"
        "ldr1_adc,"
        "ldr2_adc,"
        "ldr_fixed_adc,"
        "servo_angle_deg,"
        "V_tracked_V,"
        "I_tracked_mA,"
        "V_fixed_V,"
        "I_fixed_mA"
    );

    delay(500);
}

// =====================================================
// 8. MAIN LOOP
// =====================================================

void loop()
{
    // -------------------------------------------------
    // A. Read the three LDR sensors
    // -------------------------------------------------

    int ldrLeft = readAverageLDR(LDR_LEFT_PIN);

    int ldrRight = readAverageLDR(LDR_RIGHT_PIN);

    int ldrFixed = readAverageLDR(LDR_FIXED_PIN);

    // -------------------------------------------------
    // B. Calculate the light difference
    // -------------------------------------------------

    int difference = ldrLeft - ldrRight;

    if (REVERSE_DIRECTION)
    {
        difference = -difference;
    }

    unsigned long currentTime = millis();

    // -------------------------------------------------
    // C. Solar tracking logic
    // -------------------------------------------------

    if (
        abs(difference) > LDR_THRESHOLD &&
        currentTime - lastServoMoveTime >= SERVO_MOVE_INTERVAL
    )
    {
        int newAngle = servoAngle;

        if (difference > 0)
        {
            newAngle -= SERVO_STEP;
        }
        else
        {
            newAngle += SERVO_STEP;
        }

        newAngle = constrain(
            newAngle,
            MIN_SERVO_ANGLE,
            MAX_SERVO_ANGLE
        );

        if (newAngle != servoAngle)
        {
            servoAngle = newAngle;

            trackerServo.write(servoAngle);

            lastServoMoveTime = currentTime;
        }
    }

    // -------------------------------------------------
    // D. Read and log INA219 measurements
    // -------------------------------------------------

    currentTime = millis();

    if (currentTime - lastLogTime >= LOG_INTERVAL)
    {
        lastLogTime = currentTime;

        float trackedVoltage = 0.0;
        float trackedCurrent = 0.0;

        float fixedVoltage = 0.0;
        float fixedCurrent = 0.0;

        // Read tracked solar panel.
        if (trackedINA219Available)
        {
            trackedVoltage =
                ina219Tracked.getBusVoltage_V();

            trackedCurrent =
                ina219Tracked.getCurrent_mA();
        }

        // Read fixed solar panel.
        if (fixedINA219Available)
        {
            fixedVoltage =
                ina219Fixed.getBusVoltage_V();

            fixedCurrent =
                ina219Fixed.getCurrent_mA();
        }

        // -------------------------------------------------
        // E. CSV OUTPUT
        //
        // Keep exactly nine comma-separated fields.
        // This format is compatible with panel(2).py.
        // -------------------------------------------------

        Serial.print(millis());
        Serial.print(",");

        Serial.print(ldrLeft);
        Serial.print(",");

        Serial.print(ldrRight);
        Serial.print(",");

        Serial.print(ldrFixed);
        Serial.print(",");

        Serial.print(servoAngle);
        Serial.print(",");

        Serial.print(trackedVoltage, 3);
        Serial.print(",");

        Serial.print(trackedCurrent, 3);
        Serial.print(",");

        Serial.print(fixedVoltage, 3);
        Serial.print(",");

        Serial.println(fixedCurrent, 3);
    }

    delay(20);
}