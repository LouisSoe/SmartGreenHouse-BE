import json
import time
import threading
from datetime import datetime

import paho.mqtt.client as mqtt
from iotdb.Session import Session
from iotdb.utils.IoTDBConstants import TSDataType

# ===================== KONFIGURASI =====================

# -------- MQTT CONFIG --------
MQTT_HOST = "157.10.161.24"       # contoh: "07fc1a83ab11....s1.eu.hivemq.cloud" atau IP Mosquitto
MQTT_PORT = 1883                   # 1883 tanpa TLS, 8883 kalau TLS
MQTT_USER = "root"                     # kalau tidak pakai auth, kosongkan
MQTT_PASS = "root"                     # kalau tidak pakai auth, kosongkan
MQTT_TOPIC = "greenhouse/coffee/sensors"  # SESUAIKAN dengan topic dari perangkatmu

# -------- IoTDB CONFIG --------
IOTDB_HOST = "157.10.161.24"           # kalau IoTDB di VPS yang sama
IOTDB_PORT = 6667
IOTDB_USER = "root"
IOTDB_PASS = "root"

# Path yang sudah ADA di database kamu:
#   root.greenhouse.node1.temperature
#   root.greenhouse.node1.humidity
#   root.greenhouse.node1.soil_moisture
DEVICE_ID = "root.greenhouse.node1"
MEASUREMENTS = ["temperature", "humidity", "soil_moisture"]

# ===================== SESSION IOTDB =====================

_session_lock = threading.Lock()
_session: Session | None = None


def _reset_session():
    """Tutup session lama (kalau ada) lalu set None, supaya nanti dibuat ulang."""
    global _session
    with _session_lock:
        if _session is not None:
            try:
                _session.close()
                print("[IoTDB] Session closed (reset).")
            except Exception as e:
                print("[IoTDB] Gagal menutup session saat reset:", e)
        _session = None


def get_session() -> Session:
    """
    Singleton Session ke IoTDB. Kalau koneksi putus,
    cukup panggil _reset_session() maka berikutnya akan dibuat ulang.
    """
    global _session
    with _session_lock:
        if _session is None:
            print(f"[IoTDB] Membuat session baru ke {IOTDB_HOST}:{IOTDB_PORT} ...")
            s = Session(IOTDB_HOST, IOTDB_PORT, IOTDB_USER, IOTDB_PASS)
            # Kalau nanti pakai cluster v1.3+, bisa ganti ke s.open(True)
            s.open(False)
            _session = s
        return _session


# ===================== HELPER =====================

def parse_timestamp_ms(ts_str: str | None) -> int:
    """
    Parse string timestamp 'YYYY-MM-DD HH:MM:SS' → epoch ms.
    Kalau gagal parse / None, pakai waktu sekarang.
    """
    if not ts_str:
        return int(time.time() * 1000)

    try:
        dt = datetime.strptime(ts_str, "%Y-%m-%d %H:%M:%S")
        return int(dt.timestamp() * 1000)
    except Exception as e:
        print(f"[WARN] Gagal parse timestamp '{ts_str}': {e}. Pakai waktu sekarang.")
        return int(time.time() * 1000)


def insert_sensor_data(data: dict):
    ts_str = data.get("timestamp")
    temperature = data.get("temperature")
    humidity = data.get("humidity")
    soil_moisture = data.get("soil_moisture")

    if temperature is None or humidity is None or soil_moisture is None:
        print("[WARN] Data tidak lengkap, skip:", data)
        return

    ts_ms = parse_timestamp_ms(ts_str)

    measurements = ["temperature", "humidity", "soil_moisture"]
    values = [float(temperature), float(humidity), float(soil_moisture)]

    data_types = [
        TSDataType.FLOAT,
        TSDataType.FLOAT,
        TSDataType.FLOAT,
    ]

    try:
        session = get_session()
        session.insert_record(
            DEVICE_ID,
            ts_ms,
            measurements,
            data_types,
            values
        )
        print(
            f"[OK] Insert IoTDB @ {ts_ms} → "
            f"T={values[0]}, H={values[1]}, SM={values[2]}"
        )
    except Exception as e:
        print("[ERROR] Insert error:", e)
        _reset_session()


# ===================== MQTT CALLBACK =====================

def on_connect(client, userdata, flags, rc, properties=None):
    if rc == 0:
        print(f"[MQTT] Connected ke {MQTT_HOST}:{MQTT_PORT}, subscribe: {MQTT_TOPIC}")
        client.subscribe(MQTT_TOPIC)
    else:
        print("[MQTT] Gagal connect, rc =", rc)


def on_message(client, userdata, msg):
    try:
        raw_payload = msg.payload.decode("utf-8")
        print("[MQTT] Message dari", msg.topic, ":", raw_payload)

        data = json.loads(raw_payload)

        if isinstance(data, dict):
            insert_sensor_data(data)
        else:
            print("[WARN] Payload bukan JSON object:", data)

    except json.JSONDecodeError as e:
        print("[ERROR] Gagal parse JSON:", e)
    except Exception as e:
        print("[ERROR] Exception di on_message:", e)


# ===================== MAIN =====================

def main():
    # Tes buka session sekali (tanpa create schema)
    try:
        _ = get_session()
        print(f"[IoTDB] Session opened ke {IOTDB_HOST}:{IOTDB_PORT}")
        print("[IoTDB] Menggunakan timeseries yang sudah ada (tanpa ensure schema).")
    except Exception as e:
        print("[FATAL] Gagal inisialisasi IoTDB:", e)
        return

    # Setup MQTT
    client = mqtt.Client(mqtt.CallbackAPIVersion.VERSION2)
    client.on_connect = on_connect
    client.on_message = on_message

    if MQTT_USER:
        client.username_pw_set(MQTT_USER, MQTT_PASS)

    # Kalau pakai TLS (port 8883), bisa diaktifkan:
    # import ssl
    # client.tls_set(cert_reqs=ssl.CERT_NONE)
    # client.tls_insecure_set(True)

    print(f"[MQTT] Connecting ke {MQTT_HOST}:{MQTT_PORT} ...")
    client.connect(MQTT_HOST, MQTT_PORT, keepalive=60)

    client.loop_forever()


if __name__ == "__main__":
    main()