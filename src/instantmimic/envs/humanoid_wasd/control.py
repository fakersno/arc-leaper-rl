"""Small, testable mapping from held WASD keys to body-frame commands."""


def command_from_keys(keys, speed_mode="normal"):
    keys = {key.upper() for key in keys}
    forward_speed = {"slow": 0.4, "normal": 0.8, "fast": 1.15}[speed_mode]
    backward_speed = 0.25 if speed_mode == "slow" else 0.4
    forward = forward_speed * ("W" in keys) - backward_speed * ("S" in keys)
    if "W" in keys and "S" in keys:
        forward = 0.0
    yaw = 0.6 * (("A" in keys) - ("D" in keys))
    return forward, yaw


DEMO_COMMANDS = (
    ("STOP", 0.0, 0.0, 3.0),
    ("W / FORWARD", 0.8, 0.0, 5.0),
    ("STOP", 0.0, 0.0, 3.0),
    ("S / BACKWARD", -0.4, 0.0, 4.0),
    ("A / TURN LEFT", 0.0, 0.6, 4.0),
    ("D / TURN RIGHT", 0.0, -0.6, 4.0),
    ("W+A / LEFT ARC", 0.8, 0.6, 4.0),
    ("W+D / RIGHT ARC", 0.8, -0.6, 4.0),
    ("STOP", 0.0, 0.0, 3.0),
)
