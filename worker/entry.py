import json
from urllib.parse import parse_qs, urlsplit

from js import Date, WebSocketPair
from workers import DurableObject, Response, WorkerEntrypoint

from room_protocol import (
    MAX_PLAYERS_PER_ROOM, PALETTE, clean_chat, clean_pose, clean_player_state,
    clean_shot, clean_velocity, new_player_id, ray_hit_distance, valid_room,
    valid_username, vehicle_collision_impulses,
)


class Default(WorkerEntrypoint):
    async def fetch(self, request):
        path = urlsplit(request.url).path
        if path == "/health":
            return Response.json({"ok": True, "service": "roadster-thrust-lab"})
        if path != "/ws":
            return await self.env.ASSETS.fetch(request)
        if request.headers.get("Upgrade", "").lower() != "websocket":
            return Response("WebSocket upgrade required", status=426)

        params = parse_qs(urlsplit(request.url).query)
        username = params.get("username", [""])[0].strip()
        room = params.get("room", [""])[0].strip().upper()
        if not valid_username(username):
            return Response.json({"error": "Use 2-20 letters, numbers, spaces, _ or -."}, status=400)
        if not valid_room(room):
            return Response.json({"error": "Room codes must be 4-8 letters or numbers."}, status=400)

        room_stub = self.env.ROOMS.getByName(room)
        return await room_stub.fetch(request)


class GameRoom(DurableObject):
    def __init__(self, ctx, env):
        super().__init__(ctx, env)
        self.ctx = ctx

    def _player_for(self, websocket):
        attachment = websocket.deserializeAttachment()
        if not attachment:
            return None
        try:
            return json.loads(str(attachment))
        except (TypeError, ValueError):
            return None

    def _players(self):
        return [player for _, player in self._socket_players()]

    def _socket_players(self):
        return [(websocket, player) for websocket in self.ctx.getWebSockets() if (player := self._player_for(websocket))]

    @staticmethod
    def _public_player(player):
        return {key: player[key] for key in ("id", "username", "color", "position", "quaternion", "mode", "seat", "vehicle_id", "health")}

    def _broadcast(self, message, exclude_id=None):
        encoded = json.dumps(message, separators=(",", ":"))
        for websocket in self.ctx.getWebSockets():
            player = self._player_for(websocket)
            if not player or player["id"] == exclude_id:
                continue
            try:
                websocket.send(encoded)
            except Exception:
                websocket.close(1011, "Broadcast failed")

    def _rejected_socket(self, message):
        client, server = WebSocketPair.new().object_values()
        self.ctx.acceptWebSocket(server)
        server.send(json.dumps({"type": "rejected", "error": message}))
        return Response(None, status=101, web_socket=client)

    async def fetch(self, request):
        params = parse_qs(urlsplit(request.url).query)
        username = params.get("username", [""])[0].strip()
        room = params.get("room", [""])[0].strip().upper()
        players = self._players()
        if len(players) >= MAX_PLAYERS_PER_ROOM:
            return self._rejected_socket("That room is full (8 players maximum).")
        if any(player["username"].casefold() == username.casefold() for player in players):
            return self._rejected_socket("That username is already in this room.")

        client, server = WebSocketPair.new().object_values()
        player = {
            "id": new_player_id(),
            "username": username,
            "color": PALETTE[len(players) % len(PALETTE)],
            "room": room,
            "position": [0.0, 0.0, -30.0],
            "quaternion": [0.0, 0.0, 0.0, 1.0],
            "velocity": [0.0, 0.0, 0.0],
            "mode": "car",
            "seat": 0,
            "vehicle_id": None,
            "health": 100.0,
            "last_pose_at": 0,
            "last_chat_at": 0,
            "last_shot_at": 0,
            "collision_cooldowns": {},
        }
        server.serializeAttachment(json.dumps(player, separators=(",", ":")))
        self.ctx.acceptWebSocket(server)
        server.send(json.dumps({
            "type": "joined",
            "room": room,
            "player_id": player["id"],
            "players": [self._public_player(item) for item in players],
        }, separators=(",", ":")))
        self._broadcast({"type": "player_joined", "player": self._public_player(player)}, exclude_id=player["id"])
        return Response(None, status=101, web_socket=client)

    async def webSocketMessage(self, websocket, message):
        if not isinstance(message, str) or len(message) > 2048:
            return
        try:
            data = json.loads(message)
        except (TypeError, ValueError):
            return
        player = self._player_for(websocket)
        now = int(Date.now())
        if not player:
            return
        if data.get("type") == "pose":
            pose = clean_pose(data)
            elapsed_ms = now - player["last_pose_at"]
            if not pose or (player["last_pose_at"] and 0 <= elapsed_ms < 20):
                return
            previous_position = player["position"]
            elapsed = (now - player["last_pose_at"]) / 1000 if player["last_pose_at"] else 0
            velocity = clean_velocity(data)
            if velocity is None and 0 < elapsed <= 0.5:
                velocity = [(pose[0][axis] - previous_position[axis]) / elapsed for axis in range(3)]
                speed = sum(value * value for value in velocity) ** 0.5
                if speed > 90:
                    velocity = [value * 90 / speed for value in velocity]
            elif velocity is None:
                velocity = [0.0, 0.0, 0.0]
            player["position"], player["quaternion"] = pose
            player["velocity"] = velocity
            player["last_pose_at"] = now
            websocket.serializeAttachment(json.dumps(player, separators=(",", ":")))
            self._broadcast({"type": "player_pose", "player": self._public_player(player)}, exclude_id=player["id"])
            self._resolve_vehicle_collisions(now)
            return
        if data.get("type") == "state":
            state = clean_player_state(data)
            if not state:
                return
            player.update(state)
            websocket.serializeAttachment(json.dumps(player, separators=(",", ":")))
            self._broadcast({"type": "player_state", "player": self._public_player(player)})
            return
        if data.get("type") == "shot":
            if now - player.get("last_shot_at", 0) < 180:
                return
            shot = clean_shot(data)
            if not shot:
                return
            origin, direction = shot
            player["last_shot_at"] = now
            websocket.serializeAttachment(json.dumps(player, separators=(",", ":")))
            self._broadcast({"type": "player_shot", "shooter_id": player["id"], "origin": origin, "direction": direction})
            hit = None
            hit_distance = 5001.0
            for socket, target in self._socket_players():
                if target["id"] == player["id"] or target.get("health", 100) <= 0:
                    continue
                distance = ray_hit_distance(origin, direction, target["position"])
                if distance is not None and distance < hit_distance and distance <= 300:
                    hit = (socket, target)
                    hit_distance = distance
            if hit:
                socket, target = hit
                target["health"] = max(0.0, target.get("health", 100) - 34.0)
                socket.serializeAttachment(json.dumps(target, separators=(",", ":")))
                self._broadcast({"type": "player_hit", "target_id": target["id"], "shooter_id": player["id"], "health": target["health"]})
            return
        if data.get("type") == "chat":
            text = clean_chat(data.get("text"))
            if not text or now - player.get("last_chat_at", 0) < 500:
                return
            player["last_chat_at"] = now
            websocket.serializeAttachment(json.dumps(player, separators=(",", ":")))
            self._broadcast({"type": "chat", "message": {"id": player["id"], "username": player["username"], "text": text}})
            return

    def _resolve_vehicle_collisions(self, now):
        players = self._socket_players()
        for index, (socket_a, player_a) in enumerate(players):
            if not player_a["last_pose_at"] or now - player_a["last_pose_at"] > 250:
                continue
            for socket_b, player_b in players[index + 1:]:
                if not player_b["last_pose_at"] or now - player_b["last_pose_at"] > 250:
                    continue
                cooldown_a = player_a.setdefault("collision_cooldowns", {})
                cooldown_b = player_b.setdefault("collision_cooldowns", {})
                if now < max(cooldown_a.get(player_b["id"], 0), cooldown_b.get(player_a["id"], 0)):
                    continue
                impulses = vehicle_collision_impulses(
                    self._position_at(player_a, now), player_a["velocity"],
                    self._position_at(player_b, now), player_b["velocity"],
                )
                if not impulses:
                    continue
                impulse_a, impulse_b, impact_speed = impulses
                cooldown_until = now + 650
                cooldown_a[player_b["id"]] = cooldown_until
                cooldown_b[player_a["id"]] = cooldown_until
                socket_a.serializeAttachment(json.dumps(player_a, separators=(",", ":")))
                socket_b.serializeAttachment(json.dumps(player_b, separators=(",", ":")))
                try:
                    socket_a.send(json.dumps({
                        "type": "player_impact",
                        "source_id": player_b["id"],
                        "target_id": player_a["id"],
                        "delta_velocity": impulse_a,
                        "impact_speed": impact_speed,
                    }, separators=(",", ":")))
                    socket_b.send(json.dumps({
                        "type": "player_impact",
                        "source_id": player_a["id"],
                        "target_id": player_b["id"],
                        "delta_velocity": impulse_b,
                        "impact_speed": impact_speed,
                    }, separators=(",", ":")))
                except Exception:
                    socket_a.close(1011, "Impact delivery failed")
                    socket_b.close(1011, "Impact delivery failed")

    @staticmethod
    def _position_at(player, timestamp):
        elapsed = max(0.0, min(0.25, (timestamp - player["last_pose_at"]) / 1000))
        return [player["position"][axis] + player["velocity"][axis] * elapsed for axis in range(3)]

    async def webSocketClose(self, websocket, code, reason, was_clean):
        player = self._player_for(websocket)
        if player:
            self._broadcast({"type": "player_left", "id": player["id"]}, exclude_id=player["id"])

    async def webSocketError(self, websocket, error):
        websocket.close(1011, "WebSocket error")
