# applications/security.py
def detect_unusual_volume(history_volumes: list, multiplier: float = 3.0) -> bool:
    if not history_volumes:
        return False
    avg = sum(history_volumes[:-1]) / max(1, len(history_volumes)-1)
    today = history_volumes[-1]
    return today > avg * multiplier
