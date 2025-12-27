import pandas as pd
import requests
from datetime import datetime, date
import calendar
import time

# -----------------------------
# CONFIGURATION
# -----------------------------
cities = {
    "New York": (40.7128, -74.0060),
    "Los Angeles": (34.0522, -118.2437),
    "Chicago": (41.8781, -87.6298),
    "Houston": (29.7604, -95.3698),
    "Phoenix": (33.4484, -112.0740),
    "Philadelphia": (39.9526, -75.1652),
    "San Antonio": (29.4241, -98.4936),
    "San Diego": (32.7157, -117.1611),
    "Dallas": (32.7767, -96.7970),
    "San Jose": (37.3382, -121.8863)
}

timezones = {
    "New York": "America/New_York",
    "Los Angeles": "America/Los_Angeles",
    "Chicago": "America/Chicago",
    "Houston": "America/Chicago",
    "Phoenix": "America/Phoenix",
    "Philadelphia": "America/New_York",
    "San Antonio": "America/Chicago",
    "San Diego": "America/Los_Angeles",
    "Dallas": "America/Chicago",
    "San Jose": "America/Los_Angeles"
}

years = [2023, 2024, 2025]
months = [1,2,3,4,5,6,7,8,9,10,11,12]  # all months

# -----------------------------
# Map weather codes to readable conditions
# -----------------------------
def weather_code_to_label(code):
    # Open-Meteo weather codes reference: https://open-meteo.com/en/docs
    if code in [0, 1, 2]:  # clear / partly cloudy
        return "Sunny"
    elif code in [3, 45, 48, 51, 53, 55, 56, 57, 61, 63, 65, 66, 67, 80, 81, 82]:
        return "Rainy"
    else:
        return "Cloudy"

records = []

# -----------------------------
# DATA FETCHING LOOP
# -----------------------------
today = date.today()

for city, (lat, lon) in cities.items():
    print(f"📍 Fetching data for {city}...")
    timezone = timezones[city].replace('/', '%2F')

    for year in years:
        for month in months:
            # Skip future months in the current year
            if year == today.year and month > today.month:
                continue

            # Determine last day of month
            last_day = calendar.monthrange(year, month)[1]
            if year == today.year and month == today.month:
                last_day = today.day  # only until today
            start_date = datetime(year, month, 1).strftime("%Y-%m-%d")
            end_date = datetime(year, month, last_day).strftime("%Y-%m-%d")

            url = (
                f"https://archive-api.open-meteo.com/v1/archive?"
                f"latitude={lat}&longitude={lon}"
                f"&start_date={start_date}&end_date={end_date}"
                f"&hourly=temperature_2m,relative_humidity_2m,precipitation,wind_speed_10m,pressure_msl,weathercode"
                f"&timezone={timezone}"
            )

            try:
                r = requests.get(url)
                data = r.json()

                df = pd.DataFrame({
                    "datetime": data["hourly"]["time"],
                    "Temperature_C": data["hourly"]["temperature_2m"],
                    "Humidity_pct": data["hourly"]["relative_humidity_2m"],
                    "Precipitation_mm": data["hourly"]["precipitation"],
                    "Wind_Speed_kmh": data["hourly"]["wind_speed_10m"],
                    "Pressure_hPa": data["hourly"]["pressure_msl"],
                    "Weather_Code": data["hourly"]["weathercode"]
                })

                # Map weather code to readable label
                df["Weather_Label"] = df["Weather_Code"].apply(weather_code_to_label)
                df["Location"] = city

                records.append(df)
                print(f"✅ {city} {year}-{month:02d} fetched, {len(df)} rows")

            except Exception as e:
                print(f"⚠️ Failed for {city} {year}-{month}: {e}")

            time.sleep(1)  # avoid API rate-limit

# -----------------------------
# SAVE COMBINED DATA
# -----------------------------
if records:
    all_data = pd.concat(records, ignore_index=True)
    all_data.to_csv("weather_pro.csv", index=False)
    print(f"✅ Saved {len(all_data)} rows as weather_pro_full.csv")
else:
    print("⚠️ No data fetched.")
