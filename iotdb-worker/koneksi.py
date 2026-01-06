from datetime import datetime, timezone
import threading

from iotdb.Session import Session
from iotdb.utils.IoTDBConstants import TSDataType

# ===================== KONFIG IOTDB =====================

IOTDB_HOST = "157.10.161.24"   # IP server kamu
IOTDB_PORT = 6667
IOTDB_USER = "root"
IOTDB_PASS = "root"

DEVICE_ID = "root.greenhouse.node1"
MEASUREMENTS = ["temperature", "humidity", "soil_moisture"]

# ===================== SESSION IOTDB (REUSABLE) =====================

_session_lock = threading.Lock()
_session: Session | None = None


def _reset_session():
    global _session
    with _session_lock:
        if _session is not None:
            try:
                _session.close()
            except:
                pass
        _session = None


def get_session() -> Session:
    global _session
    with _session_lock:
        if _session is None:
            s = Session(IOTDB_HOST, IOTDB_PORT, IOTDB_USER, IOTDB_PASS)
            s.open(False)
            _session = s
        return _session


# ===================== HELPER FIELD VALUE =====================

def _field_value(f):
    """
    Ambil nilai Python dari Field IoTDB sesuai tipe datanya.
    Pastikan hasilnya selalu tipe built-in (float/int/bool/str/None)
    supaya aman di-JSON-kan.
    """
    if f is None:
        return None

    dt = f.get_data_type()

    try:
        if dt == TSDataType.FLOAT:
            return float(f.get_float_value())
        if dt == TSDataType.DOUBLE:
            return float(f.get_double_value())
        if dt == TSDataType.INT32:
            return int(f.get_int_value())
        if dt == TSDataType.INT64:
            return int(f.get_long_value())
        if dt == TSDataType.BOOLEAN:
            return bool(f.get_bool_value())
        if dt == TSDataType.TEXT:
            return str(f.get_string_value())
    except Exception as e:
        print("[IoTDB] Error reading field value:", e)

    # fallback kalau tipe tidak dikenali
    return None


# ===================== HELPER QUERY =====================

def query_range(start_dt: datetime, end_dt: datetime) -> list[dict]:
    """
    Query data dari IoTDB antara start_dt dan end_dt:
    SELECT temperature, humidity, soil_moisture FROM device WHERE time range
    """
    if start_dt.tzinfo is None:
        start_dt = start_dt.replace(tzinfo=timezone.utc)
    if end_dt.tzinfo is None:
        end_dt = end_dt.replace(tzinfo=timezone.utc)

    start_ms = int(start_dt.timestamp() * 1000)
    end_ms = int(end_dt.timestamp() * 1000)

    sql = (
        "SELECT temperature, humidity, soil_moisture "
        f"FROM {DEVICE_ID} "
        f"WHERE time >= {start_ms} AND time < {end_ms}"
    )

    rows: list[dict] = []

    try:
        session = get_session()
        data_set = session.execute_query_statement(sql)

        while data_set.has_next():
            row = data_set.next()
            ts_ms = row.get_timestamp()
            fields = row.get_fields()  # list[Field]

            temp = _field_value(fields[0]) if len(fields) > 0 else None
            hum = _field_value(fields[1]) if len(fields) > 1 else None
            soil = _field_value(fields[2]) if len(fields) > 2 else None

            ts_iso = datetime.fromtimestamp(
                ts_ms / 1000, tz=timezone.utc
            ).isoformat()

            rows.append({
                "timestamp": ts_iso,
                "temperature": temp,
                "humidity": hum,
                "soil_moisture": soil
            })

        data_set.close_operation_handle()

    except Exception as e:
        print("[IoTDB] Query error:", e)
        _reset_session()

    return rows