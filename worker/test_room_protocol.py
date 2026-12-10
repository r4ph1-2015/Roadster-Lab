import unittest

from room_protocol import clean_chat, clean_pose, clean_velocity, valid_room, valid_username, vehicle_collision_impulses


class RoomProtocolTests(unittest.TestCase):
    def test_username_and_room_validation(self):
        self.assertTrue(valid_username("Driver One"))
        self.assertFalse(valid_username("x"))
        self.assertFalse(valid_username("Bad/Name"))
        self.assertTrue(valid_room("AB12"))
        self.assertFalse(valid_room("bad-room"))

    def test_pose_is_normalized_and_checked(self):
        pose = clean_pose({"position": [1, 2, 3], "quaternion": [0, 0, 0, 1]})
        self.assertEqual(pose, ([1.0, 2.0, 3.0], [0.0, 0.0, 0.0, 1.0]))
        self.assertIsNone(clean_pose({"position": [float("nan"), 0, 0], "quaternion": [0, 0, 0, 1]}))
        self.assertIsNone(clean_pose({"position": [6000, 0, 0], "quaternion": [0, 0, 0, 1]}))

    def test_velocity_is_bounded_and_finite(self):
        self.assertEqual(clean_velocity({"velocity": [12, -3, 0]}), [12.0, -3.0, 0.0])
        self.assertIsNone(clean_velocity({"velocity": [181, 0, 0]}))
        self.assertIsNone(clean_velocity({"velocity": [float("nan"), 0, 0]}))

    def test_chat_is_compact_and_bounded(self):
        self.assertEqual(clean_chat("  hello\n  room  "), "hello room")
        self.assertIsNone(clean_chat("   \t"))
        self.assertIsNone(clean_chat("x" * 241))

    def test_head_on_collision_applies_equal_opposite_impulses(self):
        result = vehicle_collision_impulses([0, 0, 0], [20, 0, 0], [5, 0, 0], [-20, 0, 0])

        self.assertIsNotNone(result)
        impulse_a, impulse_b, impact_speed = result
        self.assertEqual(impulse_a, [-32.0, 0.0, 0.0])
        self.assertEqual(impulse_b, [32.0, 0.0, 0.0])
        self.assertEqual(impact_speed, 40)

    def test_swept_collision_catches_high_speed_tunneling(self):
        result = vehicle_collision_impulses([0, 0, 0], [80, 0, 0], [10, 0, 0], [-80, 0, 0])

        self.assertIsNotNone(result)
        self.assertEqual(result[2], 160)
        self.assertLess(result[0][0], 0)
        self.assertGreater(result[1][0], 0)

    def test_near_miss_and_receding_vehicles_do_not_collide(self):
        near_miss = vehicle_collision_impulses([0, 0, 0], [20, 0, 0], [5, 3, 0], [-20, 0, 0])
        receding = vehicle_collision_impulses([0, 0, 0], [-5, 0, 0], [5, 0, 0], [5, 0, 0])

        self.assertIsNone(near_miss)
        self.assertIsNone(receding)

    def test_swept_collision_handles_pose_timestamp_skew(self):
        stale_a_position = [0 + 15 * 0.1, 0, 0]
        current_b_position = [10, 0, 0]
        result = vehicle_collision_impulses(stale_a_position, [15, 0, 0], current_b_position, [-15, 0, 0])

        self.assertIsNotNone(result)
        self.assertLess(result[0][0], 0)
        self.assertGreater(result[1][0], 0)

    def test_swept_collision_catches_pose_after_vehicles_cross(self):
        result = vehicle_collision_impulses([6.875, 0, 0], [12.5, 0, 0], [5, 0, 0], [-12.5, 0, 0])

        self.assertIsNotNone(result)
        self.assertEqual(result[2], 25)
        self.assertLess(result[0][0], 0)
        self.assertGreater(result[1][0], 0)


if __name__ == "__main__":
    unittest.main()
