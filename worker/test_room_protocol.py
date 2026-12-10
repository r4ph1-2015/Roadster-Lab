import unittest

from room_protocol import clean_chat, clean_impact, clean_pose, valid_room, valid_username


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

    def test_chat_is_compact_and_bounded(self):
        self.assertEqual(clean_chat("  hello\n  room  "), "hello room")
        self.assertIsNone(clean_chat("   \t"))
        self.assertIsNone(clean_chat("x" * 241))

    def test_impact_payload_is_bounded(self):
        self.assertEqual(clean_impact({"target_id": "a" * 32, "delta_velocity": [1, 2, 3]}), ("a" * 32, [1.0, 2.0, 3.0]))
        self.assertIsNone(clean_impact({"target_id": "not-an-id", "delta_velocity": [1, 2, 3]}))
        self.assertIsNone(clean_impact({"target_id": "a" * 32, "delta_velocity": [81, 0, 0]}))
        self.assertIsNone(clean_impact({"target_id": "a" * 32, "delta_velocity": [10**1000, 0, 0]}))


if __name__ == "__main__":
    unittest.main()
