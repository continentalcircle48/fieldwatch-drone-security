from backend.evaluate import box_iou


def tile_windows(width, height, tile, overlap):
    if width <= tile and height <= tile:
        return []
    step = max(1, int(tile * (1 - overlap)))

    def starts(length):
        if length <= tile:
            return [0]
        values = list(range(0, length - tile + 1, step))
        return values + [length - tile] if values[-1] + tile < length else values
    return [(x, y, min(x + tile, width), min(y + tile, height)) for y in starts(height) for x in starts(width)]


def _inside_fraction(inner, outer):
    width = max(0, min(inner[2], outer[2]) - max(inner[0], outer[0]))
    height = max(0, min(inner[3], outer[3]) - max(inner[1], outer[1]))
    return width * height / ((inner[2] - inner[0]) * (inner[3] - inner[1]))


def tiled_detect(detect, image, tile=1280, overlap=0.2, edge_margin=4, containment=0.8):
    """Whole-frame pass plus native-resolution tiles, merged by class-aware NMS.

    Boxes touching an inner tile border are object fragments when a larger same-class box mostly contains them.
    """
    height, width = image.shape[:2]
    candidates = [{**item, "edge": False} for item in detect(image)]
    for x1, y1, x2, y2 in tile_windows(width, height, tile, overlap):
        for item in detect(image[y1:y2, x1:x2]):
            box = item["box"]
            edge = ((box[0] <= edge_margin and x1 > 0) or (box[1] <= edge_margin and y1 > 0)
                    or (box[2] >= x2 - x1 - edge_margin and x2 < width) or (box[3] >= y2 - y1 - edge_margin and y2 < height))
            candidates.append({**item, "box": [box[0] + x1, box[1] + y1, box[2] + x1, box[3] + y1], "edge": edge})
    kept = []
    for item in sorted(candidates, key=lambda value: value["confidence"], reverse=True):
        same = [other for other in kept if other["object_type"] == item["object_type"]]
        if any(box_iou(other["box"], item["box"]) >= 0.5 for other in same):
            continue
        if item["edge"] and any(_inside_fraction(item["box"], other["box"]) >= containment for other in same):
            continue
        kept.append(item)
    return [{key: value for key, value in item.items() if key != "edge"} for item in kept]
