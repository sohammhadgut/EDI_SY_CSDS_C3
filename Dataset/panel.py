import csv
import time
import glob
import subprocess
from datetime import datetime
from pathlib import Path
from copy import copy

import serial
from openpyxl import Workbook, load_workbook


# ============================================================
# CONFIGURATION
# ============================================================

# ------------------------------------------------------------
# Arduino serial port
# ------------------------------------------------------------

PORT = "/dev/cu.usbserial-A5069RR4"

BAUD = 9600


# ------------------------------------------------------------
# Excel save interval
# ------------------------------------------------------------

# Save Excel after every 10 readings
SAVE_EVERY = 10


# ============================================================
# FILES
# ============================================================

BASE_DIR = Path(__file__).resolve().parent


MASTER_XLSX = (
    BASE_DIR /
    "solar_tracking_log.xlsx"
)


MASTER_CSV = (
    BASE_DIR /
    "solar_tracking_log.csv"
)


SESSION_DIR = (
    BASE_DIR /
    "sessions"
)


# ============================================================
# CSV / EXCEL COLUMNS
# ============================================================

HEADERS = [

    "timestamp_local",

    "millis_ms",

    "ldr1_adc",

    "ldr2_adc",

    "ldr_fixed_adc",

    "servo_angle_deg",

    "V_tracked_V",

    "I_tracked_mA",

    "P_tracked_mW",

    "V_fixed_V",

    "I_fixed_mA",

    "P_fixed_mW"

]


# ============================================================
# SERIAL PORT HELPERS
# ============================================================

def list_serial_ports():

    """
    Find available Mac serial ports.
    """

    ports = sorted(
        glob.glob("/dev/cu.*")
    )

    return ports


def show_serial_ports():

    """
    Display available serial ports.
    """

    print()
    print("Available serial ports:")
    print("----------------------------------------------")

    ports = list_serial_ports()

    if not ports:
        print("No /dev/cu.* serial ports found.")
    else:
        for port in ports:
            print(port)

    print("----------------------------------------------")
    print()


def show_port_process(port):

    """
    Try to find which process is using the serial port.
    """

    print()
    print("Checking which process is using the port...")
    print()

    try:

        result = subprocess.run(
            ["lsof", port],
            capture_output=True,
            text=True
        )

        if result.stdout.strip():

            print(result.stdout)

        else:

            print(
                "No process information was returned."
            )

    except Exception as error:

        print(
            f"Could not check port usage: {error}"
        )

    print()


def connect_to_arduino():

    """
    Safely connect to Arduino.

    Returns:
        serial.Serial object if successful.
        None if connection fails.
    """

    print(
        f"Connecting to Arduino: {PORT}"
    )

    try:

        ser = serial.Serial(
            PORT,
            BAUD,
            timeout=2
        )

        return ser

    except serial.SerialException as error:

        print()
        print(
            "ERROR: Could not connect to Arduino."
        )

        print()
        print(error)

        error_text = str(error).lower()

        # ----------------------------------------------------
        # Resource busy
        # ----------------------------------------------------

        if (
            "resource busy" in error_text
            or "device busy" in error_text
        ):

            print()
            print(
                "The Arduino port is currently being used "
                "by another program."
            )

            print()
            print(
                "Common causes:"
            )

            print(
                "1. Arduino IDE Serial Monitor is open."
            )

            print(
                "2. Arduino IDE Serial Plotter is open."
            )

            print(
                "3. Another Python program is using the port."
            )

            print(
                "4. Another terminal is running panel.py."
            )

            print()

            show_port_process(PORT)

        # ----------------------------------------------------
        # Port not found
        # ----------------------------------------------------

        elif (
            "could not open port" in error_text
            or "no such file" in error_text
            or "not found" in error_text
        ):

            print()
            print(
                "The configured Arduino port does not exist."
            )

        print(
            "Available ports are:"
        )

        show_serial_ports()

        print(
            "If the Arduino port has changed, update:"
        )

        print()

        print(
            'PORT = "/dev/cu.usbserial-XXXXXXX"'
        )

        print()

        return None


# ============================================================
# VALIDATE ARDUINO DATA
# ============================================================

def valid_arduino_parts(parts):

    # Arduino sends exactly 9 values:
    #
    # 0 = millis
    # 1 = LDR1
    # 2 = LDR2
    # 3 = Fixed LDR
    # 4 = Servo angle
    # 5 = Tracked voltage
    # 6 = Tracked current
    # 7 = Fixed voltage
    # 8 = Fixed current

    if len(parts) != 9:
        return False

    try:

        int(parts[0])
        int(parts[1])
        int(parts[2])
        int(parts[3])
        int(parts[4])

        float(parts[5])
        float(parts[6])
        float(parts[7])
        float(parts[8])

        return True

    except ValueError:

        return False


# ============================================================
# CONVERT NUMERIC VALUE
# ============================================================

def numeric_value(value):

    number = float(value)

    if number.is_integer():
        return int(number)

    return number


# ============================================================
# SETUP WORKSHEET
# ============================================================

def setup_worksheet(worksheet):

    """
    Creates/repairs the 12-column Excel layout.
    Removes old empty separator columns if they exist.
    """

    old_headers = [

        worksheet.cell(
            row=1,
            column=c
        ).value

        for c in range(
            1,
            worksheet.max_column + 1
        )

    ]

    # --------------------------------------------------------
    # Detect old 14-column format
    # --------------------------------------------------------

    if (
        len(old_headers) >= 14
        and old_headers[6] is None
        and old_headers[10] is None
    ):

        # Delete old K column
        worksheet.delete_cols(
            11,
            1
        )

        # Delete old G column
        worksheet.delete_cols(
            7,
            1
        )

    # --------------------------------------------------------
    # Remove any extra columns
    # --------------------------------------------------------

    if worksheet.max_column > len(HEADERS):

        worksheet.delete_cols(
            len(HEADERS) + 1,
            worksheet.max_column - len(HEADERS)
        )

    # --------------------------------------------------------
    # Write headers
    # --------------------------------------------------------

    for column, header in enumerate(
        HEADERS,
        start=1
    ):

        worksheet.cell(
            row=1,
            column=column,
            value=header
        )

    worksheet.freeze_panes = "A2"

    # --------------------------------------------------------
    # Repair existing formulas
    # --------------------------------------------------------

    for row_number in range(
        2,
        worksheet.max_row + 1
    ):

        # Tracked power

        worksheet.cell(
            row=row_number,
            column=9,
            value=f"=G{row_number}*H{row_number}"
        )

        # Fixed power

        worksheet.cell(
            row=row_number,
            column=12,
            value=f"=J{row_number}*K{row_number}"
        )

        # Number formatting

        for column in [
            7,
            8,
            9,
            10,
            11,
            12
        ]:

            worksheet.cell(
                row=row_number,
                column=column
            ).number_format = "0.000"


# ============================================================
# OPEN MASTER WORKBOOK
# ============================================================

def open_master_workbook():

    if MASTER_XLSX.exists():

        workbook = load_workbook(
            MASTER_XLSX
        )

        if "Data" in workbook.sheetnames:

            worksheet = workbook["Data"]

        else:

            worksheet = workbook.active

        setup_worksheet(
            worksheet
        )

        return (
            workbook,
            worksheet
        )

    # --------------------------------------------------------
    # Create new workbook
    # --------------------------------------------------------

    workbook = Workbook()

    worksheet = workbook.active

    worksheet.title = "Data"

    setup_worksheet(
        worksheet
    )

    return (
        workbook,
        worksheet
    )


# ============================================================
# CREATE SESSION FILES
# ============================================================

def create_session_files():

    SESSION_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    session_id = datetime.now().strftime(
        "%Y-%m-%d_%H-%M-%S"
    )

    session_xlsx = (

        SESSION_DIR /
        f"solar_session_{session_id}.xlsx"

    )

    session_csv = (

        SESSION_DIR /
        f"solar_session_{session_id}.csv"

    )

    # --------------------------------------------------------
    # Excel
    # --------------------------------------------------------

    workbook = Workbook()

    worksheet = workbook.active

    worksheet.title = "Data"

    setup_worksheet(
        worksheet
    )

    workbook.save(
        session_xlsx
    )

    # --------------------------------------------------------
    # CSV
    # --------------------------------------------------------

    with session_csv.open(
        "w",
        newline="",
        encoding="utf-8"
    ) as file:

        writer = csv.writer(
            file
        )

        writer.writerow(
            HEADERS
        )

    return (
        workbook,
        worksheet,
        session_xlsx,
        session_csv
    )


# ============================================================
# CREATE DATA ROW
# ============================================================

def create_row(parts):

    timestamp = datetime.now().strftime(
        "%Y-%m-%d %H:%M:%S"
    )

    millis = numeric_value(
        parts[0]
    )

    ldr1 = numeric_value(
        parts[1]
    )

    ldr2 = numeric_value(
        parts[2]
    )

    ldr_fixed = numeric_value(
        parts[3]
    )

    servo = numeric_value(
        parts[4]
    )

    tracked_voltage = float(
        parts[5]
    )

    tracked_current = float(
        parts[6]
    )

    fixed_voltage = float(
        parts[7]
    )

    fixed_current = float(
        parts[8]
    )

    # --------------------------------------------------------
    # POWER
    # --------------------------------------------------------
    #
    # Voltage × mA = mW
    #
    # Example:
    #
    # 5 V × 200 mA = 1000 mW
    #
    # --------------------------------------------------------

    tracked_power = (
        tracked_voltage *
        tracked_current
    )

    fixed_power = (
        fixed_voltage *
        fixed_current
    )

    return [

        timestamp,

        millis,

        ldr1,

        ldr2,

        ldr_fixed,

        servo,

        tracked_voltage,

        tracked_current,

        tracked_power,

        fixed_voltage,

        fixed_current,

        fixed_power

    ]


# ============================================================
# APPEND CSV
# ============================================================

def append_csv(
    file_path,
    parts
):

    row = create_row(
        parts
    )

    file_exists = (

        file_path.exists()

        and

        file_path.stat().st_size > 0

    )

    with file_path.open(
        "a",
        newline="",
        encoding="utf-8"
    ) as file:

        writer = csv.writer(
            file
        )

        if not file_exists:

            writer.writerow(
                HEADERS
            )

        writer.writerow(
            row
        )


# ============================================================
# APPEND EXCEL
# ============================================================

def append_excel(
    worksheet,
    parts
):

    row_number = (
        worksheet.max_row + 1
    )

    # --------------------------------------------------------
    # Copy previous row formatting
    # --------------------------------------------------------

    if row_number > 2:

        previous_row = (
            row_number - 1
        )

        for column in range(
            1,
            len(HEADERS) + 1
        ):

            source = worksheet.cell(
                row=previous_row,
                column=column
            )

            target = worksheet.cell(
                row=row_number,
                column=column
            )

            if source.has_style:

                target._style = copy(
                    source._style
                )

    # --------------------------------------------------------
    # Values
    # --------------------------------------------------------

    timestamp = datetime.now().strftime(
        "%Y-%m-%d %H:%M:%S"
    )

    millis = numeric_value(
        parts[0]
    )

    ldr1 = numeric_value(
        parts[1]
    )

    ldr2 = numeric_value(
        parts[2]
    )

    ldr_fixed = numeric_value(
        parts[3]
    )

    servo = numeric_value(
        parts[4]
    )

    tracked_voltage = float(
        parts[5]
    )

    tracked_current = float(
        parts[6]
    )

    fixed_voltage = float(
        parts[7]
    )

    fixed_current = float(
        parts[8]
    )

    values = [

        timestamp,

        millis,

        ldr1,

        ldr2,

        ldr_fixed,

        servo,

        tracked_voltage,

        tracked_current,

        f"=G{row_number}*H{row_number}",

        fixed_voltage,

        fixed_current,

        f"=J{row_number}*K{row_number}"

    ]

    for column, value in enumerate(
        values,
        start=1
    ):

        worksheet.cell(
            row=row_number,
            column=column,
            value=value
        )

    # --------------------------------------------------------
    # Number formatting
    # --------------------------------------------------------

    for column in [
        7,
        8,
        9,
        10,
        11,
        12
    ]:

        worksheet.cell(
            row=row_number,
            column=column
        ).number_format = "0.000"


# ============================================================
# START PROGRAM
# ============================================================

print()

print(
    "=============================================="
)

print(
    "       SOLAR PANEL DATA LOGGER"
)

print(
    "=============================================="
)

print()


# ============================================================
# OPEN MASTER FILES
# ============================================================

master_wb, master_ws = (
    open_master_workbook()
)

master_wb.save(
    MASTER_XLSX
)


# ============================================================
# CREATE SESSION FILES
# ============================================================

(
    session_wb,
    session_ws,
    session_xlsx,
    session_csv

) = create_session_files()


# ============================================================
# CONNECT TO ARDUINO
# ============================================================

ser = connect_to_arduino()

if ser is None:

    # Close files before exiting

    try:

        master_wb.save(
            MASTER_XLSX
        )

        session_wb.save(
            session_xlsx
        )

    except Exception:
        pass

    print(
        "Program stopped."
    )

    print()

    raise SystemExit(1)


# ============================================================
# WAIT FOR ARDUINO RESET
# ============================================================

time.sleep(2)

ser.reset_input_buffer()


print()

print(
    "Arduino connected successfully."
)

print()

print(
    f"Master CSV    : {MASTER_CSV}"
)

print(
    f"Master Excel  : {MASTER_XLSX}"
)

print(
    f"Session CSV   : {session_csv}"
)

print(
    f"Session Excel : {session_xlsx}"
)

print()

print(
    "Waiting for Arduino sensor readings..."
)

print(
    "Press Ctrl+C to stop."
)

print()


# ============================================================
# MAIN LOOP
# ============================================================

row_count = 0


try:

    while True:

        # ----------------------------------------------------
        # Read serial line
        # ----------------------------------------------------

        line = ser.readline().decode(
            "utf-8",
            errors="ignore"
        ).strip()

        # Ignore empty lines

        if not line:
            continue

        # ----------------------------------------------------
        # Convert serial line to values
        # ----------------------------------------------------

        parts = [

            part.strip()

            for part in line.split(",")

        ]

        # ----------------------------------------------------
        # Ignore headers/startup messages/invalid lines
        # ----------------------------------------------------

        if not valid_arduino_parts(
            parts
        ):

            continue

        # ====================================================
        # SAVE CSV
        # ====================================================

        append_csv(
            MASTER_CSV,
            parts
        )

        append_csv(
            session_csv,
            parts
        )

        # ====================================================
        # SAVE EXCEL
        # ====================================================

        append_excel(
            master_ws,
            parts
        )

        append_excel(
            session_ws,
            parts
        )

        row_count += 1

        # ====================================================
        # TERMINAL DISPLAY
        # ====================================================

        ldr1 = int(
            parts[1]
        )

        ldr2 = int(
            parts[2]
        )

        ldr_fixed = int(
            parts[3]
        )

        servo = int(
            parts[4]
        )

        tracked_voltage = float(
            parts[5]
        )

        tracked_current = float(
            parts[6]
        )

        fixed_voltage = float(
            parts[7]
        )

        fixed_current = float(
            parts[8]
        )

        tracked_power = (
            tracked_voltage *
            tracked_current
        )

        fixed_power = (
            fixed_voltage *
            fixed_current
        )

        timestamp = datetime.now().strftime(
            "%H:%M:%S"
        )

        print(

            f"[{timestamp}] "

            f"LDR=({ldr1}, {ldr2}, {ldr_fixed}) | "

            f"Servo={servo}° | "

            f"Tracked="

            f"{tracked_voltage:.3f} V, "

            f"{tracked_current:.3f} mA, "

            f"{tracked_power:.3f} mW | "

            f"Fixed="

            f"{fixed_voltage:.3f} V, "

            f"{fixed_current:.3f} mA, "

            f"{fixed_power:.3f} mW"

        )

        # ====================================================
        # SAVE EXCEL PERIODICALLY
        # ====================================================

        if row_count % SAVE_EVERY == 0:

            master_wb.save(
                MASTER_XLSX
            )

            session_wb.save(
                session_xlsx
            )


# ============================================================
# STOP PROGRAM
# ============================================================

except KeyboardInterrupt:

    print()

    print(
        "Stopping data logger..."
    )


except serial.SerialException as error:

    print()

    print(
        "SERIAL CONNECTION ERROR:"
    )

    print(
        error
    )


# ============================================================
# FINALLY
# ============================================================

finally:

    # --------------------------------------------------------
    # Final save
    # --------------------------------------------------------

    try:

        master_wb.save(
            MASTER_XLSX
        )

        session_wb.save(
            session_xlsx
        )

    except Exception as error:

        print(
            f"Error while saving files: {error}"
        )

    # --------------------------------------------------------
    # Close Arduino connection
    # --------------------------------------------------------

    try:

        if ser is not None and ser.is_open:

            ser.close()

    except Exception:

        pass

    print()

    print(
        f"Total readings saved: {row_count}"
    )

    print()

    print(
        f"CSV: {MASTER_CSV}"
    )

    print(
        f"Excel: {MASTER_XLSX}"
    )

    print(
        f"Session CSV: {session_csv}"
    )

    print(
        f"Session Excel: {session_xlsx}"
    )

    print()

    print(
        "Data logger stopped."
    )
