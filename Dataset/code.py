import csv
import time
from datetime import datetime
from pathlib import Path

import requests


# ============================================================
# OPENWEATHERMAP CONFIGURATION
# ============================================================

API_KEY = "YOUR_OPENWEATHERMAP_API_KEY"


# ============================================================
# LOCATION
# ============================================================

# Pune
LAT = 18.477091
LON = 73.890686


# ============================================================
# FILES
# ============================================================

BASE_DIR = Path(__file__).resolve().parent

MASTER_CSV = BASE_DIR / "weather_log.csv"

SESSION_DIR = BASE_DIR / "weather_sessions"


# ============================================================
# LOGGING INTERVAL
# ============================================================

LOG_INTERVAL_SECONDS = 30


# ============================================================
# CSV COLUMNS
# ============================================================

FIELDNAMES = [
    "timestamp",
    "temp_C",
    "humidity_percent",
    "pressure_hPa",
    "cloud_cover_percent",
    "wind_speed_m_s"
]


# ============================================================
# GET WEATHER DATA
# ============================================================

def get_weather():

    if not API_KEY or API_KEY == "YOUR_OPENWEATHERMAP_API_KEY":
        raise RuntimeError(
            "OpenWeatherMap API key is missing.\n"
            "Please enter your API key in API_KEY."
        )

    url = "https://api.openweathermap.org/data/2.5/weather"

    params = {
        "lat": LAT,
        "lon": LON,
        "appid": API_KEY,
        "units": "metric"
    }

    response = requests.get(
        url,
        params=params,
        timeout=15
    )

    if response.status_code == 401:
        raise RuntimeError(
            "OpenWeatherMap returned 401 Unauthorized.\n"
            "The API key is invalid or inactive."
        )

    if response.status_code == 404:
        raise RuntimeError(
            "Weather location was not found."
        )

    if response.status_code == 429:
        raise RuntimeError(
            "OpenWeatherMap API rate limit exceeded."
        )

    response.raise_for_status()

    data = response.json()

    weather = {
        "timestamp": datetime.now().strftime(
            "%Y-%m-%d %H:%M:%S"
        ),
        "temp_C": data["main"]["temp"],
        "humidity_percent": data["main"]["humidity"],
        "pressure_hPa": data["main"]["pressure"],
        "cloud_cover_percent": data["clouds"]["all"],
        "wind_speed_m_s": data["wind"]["speed"]
    }

    return weather


# ============================================================
# CREATE CSV IF NEEDED
# ============================================================

def create_csv_if_needed(file_path):

    if (
        not file_path.exists()
        or file_path.stat().st_size == 0
    ):

        with file_path.open(
            "w",
            newline="",
            encoding="utf-8"
        ) as file:

            writer = csv.DictWriter(
                file,
                fieldnames=FIELDNAMES
            )

            writer.writeheader()


# ============================================================
# APPEND DATA TO CSV
# ============================================================

def append_to_csv(file_path, weather):

    create_csv_if_needed(file_path)

    with file_path.open(
        "a",
        newline="",
        encoding="utf-8"
    ) as file:

        writer = csv.DictWriter(
            file,
            fieldnames=FIELDNAMES
        )

        writer.writerow(weather)


# ============================================================
# CREATE SESSION FILE
# ============================================================

def create_session_file():

    SESSION_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    session_id = datetime.now().strftime(
        "%Y-%m-%d_%H-%M-%S"
    )

    session_file = (
        SESSION_DIR /
        f"weather_session_{session_id}.csv"
    )

    with session_file.open(
        "w",
        newline="",
        encoding="utf-8"
    ) as file:

        writer = csv.DictWriter(
            file,
            fieldnames=FIELDNAMES
        )

        writer.writeheader()

    return session_file


# ============================================================
# DISPLAY WEATHER READING
# ============================================================

def display_weather(weather):

    print(
        f"[{weather['timestamp']}] "
        f"Temp={weather['temp_C']}°C | "
        f"Humidity={weather['humidity_percent']}% | "
        f"Pressure={weather['pressure_hPa']} hPa | "
        f"Cloud={weather['cloud_cover_percent']}% | "
        f"Wind={weather['wind_speed_m_s']} m/s"
    )


# ============================================================
# LOG WEATHER READING
# ============================================================

def log_weather(session_file):

    try:

        weather = get_weather()

        # Save to master CSV
        append_to_csv(
            MASTER_CSV,
            weather
        )

        # Save to session CSV
        append_to_csv(
            session_file,
            weather
        )

        display_weather(weather)

        return True

    except RuntimeError as error:

        print()
        print("ERROR:")
        print(error)
        print()

        return False

    except requests.RequestException as error:

        print()
        print("NETWORK ERROR:")
        print(error)
        print()

        return False

    except KeyError as error:

        print()
        print(
            f"ERROR: Missing value in API response: {error}"
        )
        print()

        return False

    except ValueError as error:

        print()
        print(
            f"ERROR: Invalid API response: {error}"
        )
        print()

        return False


# ============================================================
# MAIN
# ============================================================

def main():

    # --------------------------------------------------------
    # CREATE SESSION FILE
    # --------------------------------------------------------

    session_file = create_session_file()

    # --------------------------------------------------------
    # CREATE MASTER CSV
    # --------------------------------------------------------

    create_csv_if_needed(
        MASTER_CSV
    )

    # --------------------------------------------------------
    # HEADER
    # --------------------------------------------------------

    print()
    print("==========================================")
    print("       WEATHER DATA LOGGER")
    print("==========================================")
    print()

    print(
        f"Master CSV  : {MASTER_CSV}"
    )

    print(
        f"Session CSV : {session_file}"
    )

    print()

    print(
        f"Location    : {LAT}, {LON}"
    )

    print(
        f"Interval    : {LOG_INTERVAL_SECONDS} seconds"
    )

    print()

    # --------------------------------------------------------
    # TEST API IMMEDIATELY
    # --------------------------------------------------------

    print(
        "Testing OpenWeatherMap API..."
    )

    print()

    success = log_weather(
        session_file
    )

    if not success:

        print(
            "=========================================="
        )

        print(
            "Weather data was NOT received."
        )

        print(
            "Please check your API key and internet connection."
        )

        print(
            "=========================================="
        )

        return

    # --------------------------------------------------------
    # START LOGGER
    # --------------------------------------------------------

    print()

    print(
        "Weather logging started."
    )

    print(
        f"New reading every {LOG_INTERVAL_SECONDS} seconds."
    )

    print()

    print(
        "Press Ctrl+C to stop."
    )

    print()

    # --------------------------------------------------------
    # ACCURATE 30-SECOND SCHEDULING
    # --------------------------------------------------------

    # Start timing from the current moment.
    next_reading = time.monotonic() + LOG_INTERVAL_SECONDS

    try:

        while True:

            # ------------------------------------------------
            # WAIT UNTIL THE NEXT SCHEDULED READING
            # ------------------------------------------------

            while True:

                remaining = (
                    next_reading - time.monotonic()
                )

                if remaining <= 0:
                    break

                # Display countdown approximately every second
                print(
                    f"\rNext reading in "
                    f"{remaining:.1f} seconds...",
                    end="",
                    flush=True
                )

                time.sleep(
                    min(1.0, remaining)
                )

            print(
                "\r" + " " * 60 + "\r",
                end="",
                flush=True
            )

            # ------------------------------------------------
            # TAKE READING
            # ------------------------------------------------

            log_weather(
                session_file
            )

            # ------------------------------------------------
            # SCHEDULE NEXT READING
            # ------------------------------------------------

            next_reading += LOG_INTERVAL_SECONDS

            # ------------------------------------------------
            # SAFETY AGAINST TIMING DRIFT
            # ------------------------------------------------

            current_time = time.monotonic()

            if next_reading <= current_time:

                next_reading = (
                    current_time +
                    LOG_INTERVAL_SECONDS
                )

    except KeyboardInterrupt:

        print()
        print()

        print(
            "=========================================="
        )

        print(
            "       WEATHER LOGGER STOPPED"
        )

        print(
            "=========================================="
        )

        print()

        print(
            f"Master CSV  : {MASTER_CSV}"
        )

        print(
            f"Session CSV : {session_file}"
        )

        print()


# ============================================================
# PROGRAM START
# ============================================================

if __name__ == "__main__":
    main()
