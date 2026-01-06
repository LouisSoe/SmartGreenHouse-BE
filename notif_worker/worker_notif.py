cat worker-notif.py
import os
import json
from datetime import datetime, timezone

from dotenv import load_dotenv
import paho.mqtt.client as mqtt
from supabase import create_client, Client

# ================== LOAD ENV ==================
load_dotenv()

SUPA_URL = os.getenv("SUPABASE_URL")
SUPA_KEY = os.getenv("SUPABASE_SERVICE_KEY")
supabase: Client = create_client(SUPA_URL, SUPA_KEY)

MQTT_BROKER = os.getenv("MQTT_BROKER")
MQTT_PORT = int(os.getenv("MQTT_PORT", "1883"))
MQTT_USERNAME = os.getenv("MQTT_USERNAME")
MQTT_PASSWORD = os.getenv("MQTT_PASSWORD")  # boleh kosong / None
MQTT_TOPIC = os.getenv("MQTT_TOPIC")

# ================== BATAS NORMAL ==================
TEMP_HIGH = 28.0
HUM_LOW   = 65.0
SOIL_LOW  = 75.0

# ================== FUNGSI INSERT NOTIF ==================
def insert_notification(sensor_id: str, sensor_name: str, value: float, message: str):
    print(f"[NOTIF] {sensor_id} | {value} -> {message}")
    supabase.table("notifications").insert({
        "sensor_id": sensor_id,
        "sensor_name": sensor_name,
        "value": float(value),
        "message": message,
        "created_at": datetime.now(timezone.utc).isoformat()
    }).execute()

# ================== CALLBACK MQTT ==================
def on_connect(client, userdata, flags, rc, properties=None):
    print("Connected to MQTT, rc =", rc)
    if rc == 0:
        client.subscribe(MQTT_TOPIC)
        print("Subscribed to:", MQTT_TOPIC)
    else:
        print("Failed to connect, return code:", rc)

def on_message(client, userdata, msg):
    try:
        payload_str = msg.payload.decode()
        print("[MQTT]", msg.topic, payload_str)

        data = json.loads(payload_str)

        temp = data.get("temperature")
        hum  = data.get("humidity")
        soil = data.get("soil_moisture")

        temp_valid = data.get("temp_valid", True)
        hum_valid  = data.get("hum_valid", True)
        soil_valid = data.get("soil_valid", True)

        # ====== CEK BATAS & BUAT NOTIF ======
        if temp_valid and temp is not None and float(temp) > TEMP_HIGH:
            insert_notification(
                "temperature",
                "Suhu Udara",
                float(temp),
                f"Suhu udara tinggi: {float(temp):.1f}°C (batas {TEMP_HIGH}°C)"
            )

        if hum_valid and hum is not None and float(hum) < HUM_LOW:
            insert_notification(
                "humidity",
                "Kelembapan Udara",
                float(hum),
                f"Kelembapan udara rendah: {float(hum):.1f}% (batas {HUM_LOW}%)"
            )

        if soil_valid and soil is not None and float(soil) < SOIL_LOW:
            insert_notification(
                "soil_moisture",
                "Kelembapan Tanah",
                float(soil),
                f"Kelembapan tanah rendah: {float(soil):.1f}% (batas {SOIL_LOW}%)"
            )

    except Exception as e:
        print("Error processing message:", e)

# ================== MAIN ==================
def main():
    print("MQTT_BROKER:", MQTT_BROKER)
    print("MQTT_PORT:", MQTT_PORT)
    print("MQTT_USERNAME:", MQTT_USERNAME)
    print("MQTT_TOPIC:", MQTT_TOPIC)

    # Pake default (MQTT v3.1.1), tanpa TLS
    client = mqtt.Client(client_id="notif_worker")

    # Kalau broker kamu butuh username/password
    if MQTT_USERNAME:
        client.username_pw_set(MQTT_USERNAME, MQTT_PASSWORD)

    client.on_connect = on_connect
    client.on_message = on_message

    print("Connecting to broker (no TLS)...")
    client.connect(MQTT_BROKER, MQTT_PORT, keepalive=60)

    client.loop_forever()

if __name__ == "__main__":
    main()