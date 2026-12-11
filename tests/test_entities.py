import unittest

from backend.pipeline.entities import EntityResolver


def detection(track_id, x=10, object_type="person", zone="Gate"):
    return {"track_id": track_id, "object_type": object_type, "zone": zone, "box": [x, 10, x + 10, 20]}


class EntityTests(unittest.TestCase):
    def setUp(self):
        self.resolver = EntityResolver(max_gap_ms=1000, max_distance=0.08)

    def assign(self, timestamp, *detections):
        return self.resolver.assign(timestamp, list(detections), 100, 100)

    def test_nearby_fragment_reuses_provisional_entity(self):
        first = self.assign(0, detection(1))[0]["entity_id"]
        second = self.assign(500, detection(2, x=11))[0]["entity_id"]
        self.assertEqual(first, second)

    def test_simultaneous_tracks_and_long_gaps_are_not_merged(self):
        first = self.assign(0, detection(1))[0]["entity_id"]
        items = self.assign(500, detection(1), detection(2, x=11))
        self.assertNotEqual(first, items[1]["entity_id"])
        self.assertNotIn(self.assign(2000, detection(3))[0]["entity_id"], [item["entity_id"] for item in items])

    def test_ambiguous_nearby_fragments_are_not_merged(self):
        first = self.assign(0, detection(1))[0]["entity_id"]
        items = self.assign(500, detection(2, x=11), detection(3, x=12))
        self.assertNotIn(first, [item["entity_id"] for item in items])
        self.assertNotEqual(items[0]["entity_id"], items[1]["entity_id"])

    def test_class_zone_and_distance_must_agree(self):
        first = self.assign(0, detection(1))[0]["entity_id"]
        for timestamp, item in [(100, detection(2, object_type="car")),
                                (200, detection(3, zone="Garage")),
                                (300, detection(4, x=50))]:
            self.assertNotEqual(first, self.assign(timestamp, item)[0]["entity_id"])

    def test_tracker_id_reused_after_long_gap_starts_new_entity(self):
        first = self.assign(0, detection(1))[0]["entity_id"]
        self.assertNotEqual(first, self.assign(2000, detection(1))[0]["entity_id"])

    def test_old_fragment_returning_does_not_duplicate_active_entity(self):
        first = self.assign(0, detection(1))[0]["entity_id"]
        self.assertEqual(self.assign(500, detection(2))[0]["entity_id"], first)
        items = self.assign(600, detection(1), detection(2))
        self.assertNotEqual(items[0]["entity_id"], items[1]["entity_id"])


if __name__ == "__main__":
    unittest.main()