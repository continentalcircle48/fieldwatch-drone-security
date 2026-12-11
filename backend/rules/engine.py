VEHICLES = {"car", "truck", "bus", "motorcycle"}
RECOMMENDATIONS = {
    "possible_loitering": "Review the linked frames, dispatch a guard or issue a two-way audio warning, and keep the drone on station.",
    "restricted_zone_entry": "Treat as a possible intrusion: verify the linked frames, notify on-site security per site policy, and keep the drone tracking the person.",
    "after_hours_vehicle": "Check the vehicle against expected staff or deliveries, capture a plate-readable frame if possible, and watch for repeat passes.",
    "repeated_after_hours_visits": "Possible reconnaissance: escalate to security, review every linked sighting, and increase patrol frequency at this entrance.",
    "low_battery": "Return the drone to its dock and hand coverage to fixed cameras until it is recharged.",
    "crowd_gathering": "Check whether the gathering is expected (event, shift change); if not, notify security and keep the drone observing the area.",
}


class RuleEngine:
    def __init__(self, config):
        self.config = config
        self.presence = {}
        self.alerted = set()
        self.restricted = {zone.lower() for zone in config.get("restricted_zones", [])}
        self.restricted_seen = {}

    def evaluate(self, timestamp_ms, scenario_time, detections, telemetry):
        alerts = []
        current = set()
        observed_zones = {}
        max_gap = self.config["max_observation_gap_seconds"] * 1000
        night = scenario_time.hour >= self.config["night_start_hour"] or scenario_time.hour < self.config["night_end_hour"]
        for detection in detections:
            track_id = detection.get("track_id")
            entity_id = detection.get("entity_id")
            zone = detection.get("zone")
            if entity_id is None:
                continue
            name = detection.get("label") or detection["object_type"].capitalize()
            if zone and zone.lower() in self.restricted:
                last = self.restricted_seen.get((entity_id, zone))
                if last is None or timestamp_ms - last > max_gap:
                    alerts.append({"type": "restricted_zone_entry", "severity": "high", "zone": zone, "track_id": track_id,
                                   "entity_id": entity_id, "first_seen_ms": timestamp_ms,
                                   "message": f"{name} observed in restricted zone {zone}."})
                self.restricted_seen[(entity_id, zone)] = timestamp_ms
            if detection["object_type"] in VEHICLES and night:
                if self.config.get("after_hours_vehicles") and ("vehicle", entity_id) not in self.alerted:
                    alerts.append({"type": "after_hours_vehicle", "severity": "medium", "zone": zone, "track_id": track_id,
                                   "entity_id": entity_id, "first_seen_ms": timestamp_ms,
                                   "message": f"{name} observed" + (f" at {zone}" if zone else "") + " during restricted hours."})
                    self.alerted.add(("vehicle", entity_id))
                threshold = self.config.get("repeat_visit_threshold")
                visits = detection.get("visit_count", 0)
                if threshold and visits >= threshold and ("repeat", entity_id) not in self.alerted:
                    alerts.append({"type": "repeated_after_hours_visits", "severity": "high", "zone": zone, "track_id": track_id,
                                   "entity_id": entity_id, "first_seen_ms": timestamp_ms,
                                   "message": f"{name} returned {visits} times during restricted hours" + (f", latest at {zone}" if zone else "")
                                              + "; repeat visits are associations by description, not verified identity."})
                    self.alerted.add(("repeat", entity_id))
            if detection["object_type"] != "person":
                continue
            observed_zones[entity_id] = zone
            if not zone:
                continue
            key = (entity_id, zone)
            current.add(key)
            previous = self.presence.get(key)
            if previous is None or timestamp_ms - previous[1] > max_gap:
                previous = (timestamp_ms, timestamp_ms)
                self.alerted.discard(("loitering", key))
            self.presence[key] = (previous[0], timestamp_ms)
            elapsed = timestamp_ms - previous[0]
            alert_key = ("loitering", key)
            if night and elapsed >= self.config["loiter_seconds"] * 1000 and alert_key not in self.alerted:
                alerts.append({"type": "possible_loitering", "severity": "high", "zone": zone,
                               "track_id": track_id, "entity_id": entity_id, "first_seen_ms": previous[0],
                               "message": f"Person repeatedly observed near {zone} for {elapsed / 1000:.0f} seconds during restricted hours; continuity is not confirmed."})
                self.alerted.add(alert_key)
        for key in list(self.presence):
            moved_zone = key[0] in observed_zones and observed_zones[key[0]] != key[1]
            expired = timestamp_ms - self.presence[key][1] > max_gap
            if key not in current and (expired or moved_zone):
                del self.presence[key]
                self.alerted.discard(("loitering", key))
        crowd = self.config.get("crowd_threshold")
        if crowd:
            people = sum(detection["object_type"] == "person" for detection in detections)
            if people >= crowd and "crowd" not in self.alerted:
                alerts.append({"type": "crowd_gathering", "severity": "medium", "zone": None, "track_id": None, "entity_id": None,
                               "first_seen_ms": timestamp_ms, "message": f"{people} people detected in view (threshold {crowd})."})
                self.alerted.add("crowd")
            elif people < crowd * 0.8:
                self.alerted.discard("crowd")
        if telemetry["battery_percent"] <= self.config["low_battery_percent"]:
            if "low_battery" not in self.alerted:
                alerts.append({"type": "low_battery", "severity": "high", "zone": None, "track_id": None,
                               "entity_id": None, "first_seen_ms": timestamp_ms,
                               "message": f"Simulated battery is low: {telemetry['battery_percent']}%."})
                self.alerted.add("low_battery")
        else:
            self.alerted.discard("low_battery")
        return alerts