import math
import re
import secrets

MAX_PLAYERS_PER_ROOM = 8
MAX_CHAT_LENGTH = 240
ROOM_PATTERN = re.compile(r"^[A-Z0-9]{4,8}$")
USERNAME_PATTERN = re.compile(r"^[A-Za-z0-9 _-]{2,20}$")
PALETTE = ["#e85d4a", "#41a6a0", "#e4b54a", "#658bd6", "#c276aa", "#83ad64", "#d8874a", "#9b83d5"]


def valid_username(value):
    return isinstance(value, str) and USERNAME_PATTERN.fullmatch(value) is not None


def valid_room(value):
    return isinstance(value, str) and ROOM_PATTERN.fullmatch(value) is not None


def new_player_id():
    return secrets.token_hex(16)


def clean_chat(value):
    if not isinstance(value, str):
        return None
    # Chat is rendered as text, but normalize whitespace here so a message
    # cannot turn the compact panel into a large block of blank lines.
    message = " ".join(value.split())
    if not message or len(message) > MAX_CHAT_LENGTH:
        return None
    return message


def clean_pose(data):
    if not isinstance(data, dict):
        return None
    position = data.get("position")
    quaternion = data.get("quaternion")
    if not isinstance(position, list) or len(position) != 3:
        return None
    if not isinstance(quaternion, list) or len(quaternion) != 4:
        return None
    values = position + quaternion
    if any(not isinstance(value, (int, float)) or isinstance(value, bool) or not math.isfinite(value) for value in values):
        return None
    x, y, z = position
    if abs(x) > 5000 or abs(z) > 5000 or not -100 <= y <= 5000:
        return None
    length = math.sqrt(sum(value * value for value in quaternion))
    if not 0.5 <= length <= 1.5:
        return None
    return [float(value) for value in position], [value / length for value in quaternion]


def clean_velocity(data):
    velocity = data.get("velocity") if isinstance(data, dict) else None
    if not isinstance(velocity, list) or len(velocity) != 3:
        return None
    if any(not isinstance(value, (int, float)) or isinstance(value, bool) or not math.isfinite(value) or abs(value) > 180 for value in velocity):
        return None
    return [float(value) for value in velocity]


def vehicle_collision_impulses(position_a, velocity_a, position_b, velocity_b, radius=3.6, horizon=0.3):
    relative_x = position_a[0] - position_b[0]
    relative_z = position_a[2] - position_b[2]
    velocity_x = velocity_a[0] - velocity_b[0]
    velocity_z = velocity_a[2] - velocity_b[2]
    distance_squared = relative_x * relative_x + relative_z * relative_z
    radius_squared = radius * radius
    time_to_contact = 0.0
    speed_squared = velocity_x * velocity_x + velocity_z * velocity_z
    approach = relative_x * velocity_x + relative_z * velocity_z

    if distance_squared > radius_squared:
        if speed_squared < 1e-8 or approach >= 0:
            return None
        discriminant = approach * approach - speed_squared * (distance_squared - radius_squared)
        if discriminant < 0:
            return None
        time_to_contact = (-approach - math.sqrt(discriminant)) / speed_squared
        if time_to_contact < 0 or time_to_contact > horizon:
            return None
    elif approach >= 0 and speed_squared >= 1e-8:
        discriminant = approach * approach - speed_squared * (distance_squared - radius_squared)
        if discriminant < 0:
            return None
        time_to_contact = (-approach - math.sqrt(discriminant)) / speed_squared
        if time_to_contact > 0 or time_to_contact < -horizon:
            return None

    contact_x = relative_x + velocity_x * time_to_contact
    contact_z = relative_z + velocity_z * time_to_contact
    contact_distance = math.hypot(contact_x, contact_z)
    if contact_distance < 1e-5:
        relative_speed = math.hypot(velocity_x, velocity_z)
        if relative_speed < 1e-5:
            return None
        normal_x = -velocity_x / relative_speed
        normal_z = -velocity_z / relative_speed
    else:
        normal_x = contact_x / contact_distance
        normal_z = contact_z / contact_distance

    vertical_gap = position_a[1] - position_b[1] + (velocity_a[1] - velocity_b[1]) * time_to_contact
    if abs(vertical_gap) > 2.4:
        return None
    closing_speed = -(velocity_x * normal_x + velocity_z * normal_z)
    if closing_speed < 1.0:
        return None

    delta_speed = min(55.0, closing_speed * 0.8)
    impulse_a = [normal_x * delta_speed, 0.0, normal_z * delta_speed]
    impulse_b = [-impulse_a[0], 0.0, -impulse_a[2]]
    return impulse_a, impulse_b, closing_speed


def clean_player_state(data):
    if not isinstance(data, dict):
        return None
    mode = data.get("mode")
    if mode not in ("car", "foot", "passenger"):
        return None
    seat = data.get("seat", -1)
    if not isinstance(seat, int) or isinstance(seat, bool) or not -1 <= seat <= 3:
        return None
    vehicle_id = data.get("vehicle_id")
    if vehicle_id is not None and (not isinstance(vehicle_id, str) or len(vehicle_id) > 64):
        return None
    health = data.get("health", 100)
    if not isinstance(health, (int, float)) or isinstance(health, bool) or not 0 <= health <= 100:
        return None
    return {"mode": mode, "seat": seat, "vehicle_id": vehicle_id, "health": float(health)}


def clean_shot(data):
    if not isinstance(data, dict):
        return None
    origin = data.get("origin")
    direction = data.get("direction")
    if not isinstance(origin, list) or len(origin) != 3:
        return None
    if not isinstance(direction, list) or len(direction) != 3:
        return None
    values = origin + direction
    if any(not isinstance(value, (int, float)) or isinstance(value, bool) or not math.isfinite(value) for value in values):
        return None
    if any(abs(value) > 5000 for value in origin):
        return None
    length = math.sqrt(sum(value * value for value in direction))
    if length < .999 or length > 1.001:
        direction = [value / length for value in direction]
    return [float(value) for value in origin], [float(value) for value in direction]


def ray_hit_distance(origin, direction, target, radius=1.15):
    ox, oy, oz = origin
    dx, dy, dz = direction
    tx, ty, tz = target
    rel_x, rel_y, rel_z = ox - tx, oy - ty, oz - tz
    along = -(rel_x * dx + rel_y * dy + rel_z * dz)
    closest = along if along > 0 else 0.0
    cx = rel_x + dx * closest
    cy = rel_y + dy * closest
    cz = rel_z + dz * closest
    perpendicular = math.sqrt(cx * cx + cy * cy + cz * cz)
    if perpendicular <= radius:
        return closest
    return None
