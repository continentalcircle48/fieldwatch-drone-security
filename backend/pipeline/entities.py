def point_in_polygon(point, polygon):
    if len(polygon) < 3:
        raise ValueError("A zone needs at least three points")
    x, y = point
    inside = False
    previous = polygon[-1]
    for current in polygon:
        x1, y1 = previous
        x2, y2 = current
        if (y1 > y) != (y2 > y) and x < (x2 - x1) * (y - y1) / (y2 - y1) + x1:
            inside = not inside
        previous = current
    return inside


def find_zone(box, width, height, zones):
    x1, y1, x2, y2 = box
    point = ((x1 + x2) / (2 * width), y2 / height)
    for name, polygon in zones.items():
        if point_in_polygon(point, polygon):
            return name
    return None


class EntityResolver:
    def __init__(self, max_gap_ms=2000, max_distance=0.08):
        self.max_gap_ms = max_gap_ms
        self.max_distance = max_distance
        self.entities = {}
        self.tracks = {}
        self.next_id = 1

    def _center(self, detection, width, height):
        x1, y1, x2, y2 = detection["box"]
        return ((x1 + x2) / (2 * width), y2 / height)

    def assign(self, timestamp_ms, detections, width, height):
        tracked = [item for item in detections if item.get("track_id") is not None]
        for item in tracked:
            track = (item["object_type"], item["track_id"])
            entity_id = self.tracks.get(track)
            if entity_id is not None:
                entity = self.entities[entity_id]
                gap = timestamp_ms - entity["last_seen_ms"]
                if entity["track"] != track or gap < 0 or gap > self.max_gap_ms:
                    del self.tracks[track]
        active = {(item["object_type"], item["track_id"]) for item in tracked}
        new = [item for item in tracked if (item["object_type"], item["track_id"]) not in self.tracks]
        candidates = {}
        for item in new:
            track = (item["object_type"], item["track_id"])
            x, y = self._center(item, width, height)
            candidates[track] = []
            for entity_id, entity in self.entities.items():
                gap = timestamp_ms - entity["last_seen_ms"]
                if entity["track"] in active or entity["object_type"] != item["object_type"] or not 0 < gap <= self.max_gap_ms:
                    continue
                if entity["zone"] and item.get("zone") and entity["zone"] != item["zone"]:
                    continue
                distance = ((entity["center"][0] - x) ** 2 + (entity["center"][1] - y) ** 2) ** 0.5
                if distance <= self.max_distance:
                    candidates[track].append(entity_id)
        claimed = set()
        for item in tracked:
            track = (item["object_type"], item["track_id"])
            entity_id = self.tracks.get(track)
            if entity_id is None:
                options = candidates[track]
                if len(options) == 1 and sum(options[0] in values for values in candidates.values()) == 1:
                    entity_id = options[0]
            if entity_id in claimed:
                entity_id = None
            if entity_id is None:
                entity_id = self.next_id
                self.next_id += 1
            claimed.add(entity_id)
            self.tracks[track] = entity_id
            self.entities[entity_id] = {"object_type": item["object_type"], "track": track,
                                        "last_seen_ms": timestamp_ms, "center": self._center(item, width, height),
                                        "zone": item.get("zone")}
            item["entity_id"] = entity_id
        return detections