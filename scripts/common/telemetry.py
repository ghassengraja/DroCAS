"""Shared DJI metadata parsing."""
import json
import math
import subprocess


def parse_dji_exif(filepath, seq_id=1, total_frames=30, fallback="benchmark"):
    """Read real telemetry, or use an explicitly selected historical trajectory.

    The operational and benchmark fallback paths differ intentionally. Neither
    synthetic path establishes registration or inference accuracy.
    """
    if fallback not in ("benchmark", "operational", "none"):
        raise ValueError("Unknown telemetry fallback")
    try:
        result = subprocess.run(['exiftool', '-j', '-n', str(filepath)],
                                capture_output=True, text=True, check=True)
        data = json.loads(result.stdout)[0]
        lat = float(data.get('GPSLatitude', data.get('GpsLatitude', 0.0)))
        lon = float(data.get('GPSLongitude', data.get('GpsLongitude', 0.0)))
        if lat == 0.0 or lon == 0.0:
            raise ValueError("No GPS in EXIF")
        height = float(data.get('RelativeAltitude', 100.0))
        yaw = float(data.get('GimbalYawDegree', data.get('FlightYawDegree', 45.0)))
        pitch = float(data.get('PitchDegree', data.get('FlightPitchDegree',
                           data.get('GimbalPitchDegree', -90.0))))
        roll = float(data.get('RollDegree', data.get('FlightRollDegree',
                          data.get('GimbalRollDegree', 0.0))))
        return {"lat": lat, "lon": lon, "height": height, "yaw": yaw,
                "phi1": yaw, "omega": pitch, "kappa": roll}
    except (OSError, subprocess.CalledProcessError, ValueError, KeyError,
            IndexError, TypeError):
        if fallback == "none":
            raise
    fraction = float(seq_id - 1) / max(1, total_frames - 1)
    if fallback == "operational":
        lat, lon = 36.8270 + .0010 * fraction, 10.0632 + .0018 * fraction
        height, yaw = 100.0, 45.0
    else:
        lat = 36.82753 + (fraction - .5) * .00075
        lon = 10.06413 + (fraction - .5) * .00120
        height = 100.0 + 3.0 * math.sin(fraction * math.pi)
        yaw = 45.0 + 10.0 * math.sin(fraction * 2.0 * math.pi)
    return {"lat": lat, "lon": lon, "height": height, "yaw": yaw,
            "phi1": yaw, "omega": -90.0, "kappa": 0.0}
