"""Final test helpers for Isolation Forest anomaly scoring."""
from .trainer import _key_set

def test_event_keys(events):
    """Extract stable symbol/time keys for the final held-out report."""
    return _key_set(events)
