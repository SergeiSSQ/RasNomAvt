import os

os.environ["FLAGS_use_mkldnn"] = "0"
os.environ["FLAGS_enable_pir_api"] = "0"

from fastapi import FastAPI, UploadFile, File
from paddleocr import PaddleOCR
from ultralytics import YOLO
import uvicorn
import tempfile
import re
import cv2

app = FastAPI()

ocr = PaddleOCR(
    lang="en",
    use_doc_orientation_classify=False,
    use_doc_unwarping=False,
    use_textline_orientation=False,
    enable_mkldnn=False
)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
VEHICLE_MODEL_PATH = os.path.join(BASE_DIR, "yolov8n.pt")

vehicle_model = YOLO(VEHICLE_MODEL_PATH)

VIDEO_FRAME_TARGET_WIDTH = 1280
VIDEO_FIRST_SAMPLE_SECONDS = [0.5, 1.0]
VIDEO_FRAME_INTERVAL_SECONDS = 1.0

ALLOWED_LETTERS = "ABEKMHOPCTYX"
VEHICLE_CLASS_IDS = {2, 3, 5, 7}
VALID_REGION_CODES = {
    "01", "02", "102", "702", "03", "04", "05", "06", "07", "08", "09",
    "10", "11", "12", "13", "113", "14", "15", "16", "116", "716", "17",
    "18", "118", "19", "20", "21", "121", "22", "122", "23", "93", "123",
    "193", "24", "84", "88", "124", "25", "125", "26", "126", "27", "127",
    "28", "29", "30", "31", "32", "33", "34", "134", "35", "36", "136",
    "37", "38", "85", "138", "39", "91", "40", "41", "82", "42", "142",
    "43", "44", "45", "46", "47", "147", "48", "49", "50", "90", "150",
    "190", "750", "790", "550", "51", "52", "152", "252", "53", "54",
    "154", "55", "155", "56", "156", "57", "58", "59", "81", "159", "60",
    "61", "161", "761", "62", "63", "163", "763", "64", "164", "65", "66",
    "96", "196", "67", "68", "69", "70", "71", "72", "73", "173", "74",
    "174", "774", "75", "80", "76", "77", "97", "99", "177", "197", "199",
    "777", "797", "799", "977", "78", "98", "178", "198", "79", "82", "83",
    "86", "186", "87", "89", "92", "94", "95"
}

LATIN_TO_CYRILLIC = {
    "A": "\u0410",
    "B": "\u0412",
    "E": "\u0415",
    "K": "\u041a",
    "M": "\u041c",
    "H": "\u041d",
    "O": "\u041e",
    "P": "\u0420",
    "C": "\u0421",
    "T": "\u0422",
    "Y": "\u0423",
    "X": "\u0425",
}

COMMON_FIXES = {
    "Z": "7",
    "I": "1",
    "L": "1",
    "S": "5",
    "U": "Y",
    "N": "H",
    "\u041e": "O",
    "\u0410": "A",
    "\u0412": "B",
    "\u0415": "E",
    "\u041a": "K",
    "\u041c": "M",
    "\u041d": "H",
    "\u0420": "P",
    "\u0421": "C",
    "\u0422": "T",
    "\u0423": "Y",
    "\u0425": "X",
}


@app.post("/recognize")
async def recognize(file: UploadFile = File(...)):
    suffix = os.path.splitext(file.filename)[1]

    with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
        tmp.write(await file.read())
        image_path = tmp.name

    try:
        result = recognize_image(image_path)
        return result
    finally:
        if os.path.exists(image_path):
            os.remove(image_path)


@app.post("/recognize_video")
async def recognize_video(file: UploadFile = File(...)):
    suffix = os.path.splitext(file.filename)[1]

    with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
        tmp.write(await file.read())
        video_path = tmp.name

    try:
        result = recognize_video_file(video_path)
        return result
    finally:
        if os.path.exists(video_path):
            os.remove(video_path)


def recognize_video_file(video_path):
    capture = cv2.VideoCapture(video_path)

    if not capture.isOpened():
        return make_response(
            [],
            0,
            "Не удалось открыть видео",
            False,
            0,
            "Ошибка чтения видео"
        )

    fps = capture.get(cv2.CAP_PROP_FPS)
    frame_count = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))

    if fps <= 0:
        fps = 25

    duration = frame_count / fps if frame_count > 0 else 0
    frame_indices = build_video_frame_indices(frame_count, fps, duration)
    checked_frames = 0
    found_plates = []
    raw_texts = []
    best_confidence = 0
    vehicle_detected = False
    max_vehicle_count = 0

    for frame_index in frame_indices:
        capture.set(cv2.CAP_PROP_POS_FRAMES, frame_index)
        success, frame = capture.read()

        if not success:
            continue

        checked_frames += 1
        seconds = frame_index / fps
        frame = resize_video_frame(frame, VIDEO_FRAME_TARGET_WIDTH)

        result = recognize_video_frame(frame)

        vehicle_detected = vehicle_detected or result["vehicleDetected"]
        max_vehicle_count = max(max_vehicle_count, result["vehicleCount"])
        best_confidence = max(best_confidence, result["confidence"])

        if result["rawText"]:
            raw_texts.append(f"Кадр {seconds:.1f} сек:\n{result['rawText']}")

        for plate in result["plates"]:
            add_unique_plate(found_plates, plate)

    capture.release()

    if len(found_plates) == 0:
        message = "Видео обработано, номер не найден"

        if checked_frames == 0:
            message = "В видео не удалось получить кадры"

        return make_response(
            [],
            best_confidence,
            "\n\n".join(raw_texts),
            vehicle_detected,
            max_vehicle_count,
            message
        )

    return make_response(
        found_plates,
        best_confidence,
        "\n\n".join(raw_texts),
        vehicle_detected,
        max_vehicle_count,
        f"Видео обработано. Проверено кадров: {checked_frames}"
    )


def build_video_frame_indices(frame_count, fps, duration):
    if frame_count <= 0:
        return [0]

    seconds = []

    for second in VIDEO_FIRST_SAMPLE_SECONDS:
        if duration <= 0 or second < duration:
            seconds.append(second)

    if duration > 0:
        second = VIDEO_FRAME_INTERVAL_SECONDS

        while second < duration:
            seconds.append(second)
            second += VIDEO_FRAME_INTERVAL_SECONDS

        seconds.append(max(0.0, duration - 0.4))

    indices = []

    for second in seconds:
        index = int(second * fps)
        index = max(0, min(frame_count - 1, index))

        if index not in indices:
            indices.append(index)

    indices.sort()
    return indices


def resize_video_frame(frame, target_width):
    height, width = frame.shape[:2]

    if width <= target_width:
        return frame

    scale = target_width / width

    return cv2.resize(
        frame,
        None,
        fx=scale,
        fy=scale,
        interpolation=cv2.INTER_AREA
    )


def select_video_plate_candidates(candidates):
    selected = []

    for candidate in candidates:
        x1, y1, x2, y2 = candidate["bbox"]
        width = max(1, x2 - x1)
        height = max(1, y2 - y1)
        area = width * height
        aspect = width / height

        if width < 45 or height < 12:
            continue

        if area > 35000:
            continue

        if aspect < 2.0 or aspect > 6.8:
            continue

        aspect_score = 1.0 - min(abs(aspect - 4.2) / 4.2, 1.0)
        size_score = min(area / 9000, 1.0)
        candidate["video_score"] = aspect_score * 0.65 + size_score * 0.35
        selected.append(candidate)

    selected.sort(
        key=lambda item: item.get("video_score", 0),
        reverse=True
    )

    return selected[:4]


def recognize_video_frame(image):
    vehicles = detect_vehicles(image)
    vehicle_count = len(vehicles)

    if vehicle_count == 0:
        return make_response(
            [],
            0,
            "\u0410\u0432\u0442\u043e\u043c\u043e\u0431\u0438\u043b\u044c \u043d\u0435 \u043e\u0431\u043d\u0430\u0440\u0443\u0436\u0435\u043d",
            False,
            0,
            "\u0410\u0432\u0442\u043e\u043c\u043e\u0431\u0438\u043b\u044c \u043d\u0435 \u043e\u0431\u043d\u0430\u0440\u0443\u0436\u0435\u043d"
        )

    found_entries = []
    raw_texts = []
    best_confidence = 0

    plate_candidates = select_video_plate_candidates(
        get_plate_candidates_with_boxes(image)
    )

    for candidate in plate_candidates:
        vehicle = find_related_vehicle(candidate["bbox"], vehicles)

        if vehicle is None:
            continue

        text, confidence = run_ocr(candidate["image"])

        if text:
            raw_texts.append(text)

        for plate in find_all_russian_plates(text):
            add_plate_entry(found_entries, plate, vehicle["bbox"])

        best_confidence = max(best_confidence, confidence)

    if len(get_not_ambiguous_plates(found_entries)) == 0:
        for vehicle in vehicles[:3]:
            vehicle_crop = crop_vehicle_area(image, vehicle["bbox"])

            for candidate in build_video_vehicle_candidates(vehicle_crop):
                text, confidence = run_ocr(candidate)

                if text:
                    raw_texts.append(text)

                for plate in find_all_russian_plates(text):
                    add_plate_entry(found_entries, plate, vehicle["bbox"])

                best_confidence = max(best_confidence, confidence)

    plates = get_not_ambiguous_plates(found_entries)

    return make_response(
        plates,
        best_confidence,
        "\n".join(raw_texts),
        True,
        vehicle_count,
        "\u041a\u0430\u0434\u0440 \u0432\u0438\u0434\u0435\u043e \u043e\u0431\u0440\u0430\u0431\u043e\u0442\u0430\u043d"
    )


def build_video_vehicle_candidates(vehicle_crop):
    candidates = []

    if vehicle_crop is None or vehicle_crop.size == 0:
        return candidates

    for candidate in get_plate_candidates(vehicle_crop)[:1]:
        candidates.append(candidate)

    height, width = vehicle_crop.shape[:2]

    crops = [
        vehicle_crop[int(height * 0.35):height, int(width * 0.08):int(width * 0.92)],
        vehicle_crop[int(height * 0.45):height, int(width * 0.16):int(width * 0.84)]
    ]

    for crop in crops:
        if crop.size == 0:
            continue

        candidates.append(prepare_plate_image(crop))

    return candidates[:2]


def recognize_image(image_path):
    image = cv2.imread(image_path)

    if image is None:
        return make_response(
            [],
            0,
            "\u041d\u0435 \u0443\u0434\u0430\u043b\u043e\u0441\u044c \u043e\u0442\u043a\u0440\u044b\u0442\u044c \u0438\u0437\u043e\u0431\u0440\u0430\u0436\u0435\u043d\u0438\u0435",
            False,
            0,
            "\u041e\u0448\u0438\u0431\u043a\u0430 \u0447\u0442\u0435\u043d\u0438\u044f \u0444\u043e\u0442\u043e"
        )

    vehicles = detect_vehicles(image)
    vehicle_count = len(vehicles)

    if vehicle_count == 0:
        return make_response(
            [],
            0,
            "\u0410\u0432\u0442\u043e\u043c\u043e\u0431\u0438\u043b\u044c \u043d\u0435 \u043e\u0431\u043d\u0430\u0440\u0443\u0436\u0435\u043d. OCR \u043d\u043e\u043c\u0435\u0440\u0430 \u043d\u0435 \u043f\u0440\u0438\u043d\u044f\u0442.",
            False,
            0,
            "\u0410\u0432\u0442\u043e\u043c\u043e\u0431\u0438\u043b\u044c \u043d\u0435 \u043e\u0431\u043d\u0430\u0440\u0443\u0436\u0435\u043d"
        )

    plates, confidence, raw_text = recognize_plates_near_vehicles(image, vehicles)

    if len(plates) == 0:
        return make_response(
            [],
            confidence,
            raw_text,
            True,
            vehicle_count,
            "\u0410\u0432\u0442\u043e\u043c\u043e\u0431\u0438\u043b\u044c \u043d\u0430\u0439\u0434\u0435\u043d, \u043d\u043e \u043d\u043e\u043c\u0435\u0440 \u043d\u0435 \u0440\u0430\u0441\u043f\u043e\u0437\u043d\u0430\u043d"
        )

    return make_response(
        plates,
        confidence,
        raw_text,
        True,
        vehicle_count,
        "\u0410\u0432\u0442\u043e\u043c\u043e\u0431\u0438\u043b\u044c \u0438 \u043d\u043e\u043c\u0435\u0440 \u043d\u0430\u0439\u0434\u0435\u043d\u044b"
    )


def make_response(plates, confidence, raw_text, vehicle_detected, vehicle_count, message):
    return {
        "plate": plates[0] if len(plates) > 0 else "",
        "plates": plates,
        "confidence": confidence,
        "rawText": raw_text,
        "vehicleDetected": vehicle_detected,
        "vehicleCount": vehicle_count,
        "message": message
    }


def detect_vehicles(image):
    detections = []
    height, width = image.shape[:2]

    results = vehicle_model.predict(
        source=image,
        imgsz=640,
        conf=0.35,
        verbose=False
    )

    for result in results:
        if result.boxes is None:
            continue

        for box in result.boxes:
            class_id = int(box.cls[0])

            if class_id not in VEHICLE_CLASS_IDS:
                continue

            confidence = float(box.conf[0])
            x1, y1, x2, y2 = box.xyxy[0].tolist()

            x1 = max(0, int(x1))
            y1 = max(0, int(y1))
            x2 = min(width, int(x2))
            y2 = min(height, int(y2))

            if x2 <= x1 or y2 <= y1:
                continue

            area = (x2 - x1) * (y2 - y1)

            if area < 1200:
                continue

            detections.append({
                "bbox": (x1, y1, x2, y2),
                "confidence": confidence,
                "area": area
            })

    detections.sort(key=lambda item: item["area"], reverse=True)
    return detections


def recognize_plates_near_vehicles(image, vehicles):
    found_entries = []
    raw_texts = []
    best_confidence = 0
    vehicle_region_groups = {}

    ocr_regions = run_ocr_regions(image)

    for region in ocr_regions:
        text = region["text"]
        confidence = region["confidence"]
        text_bbox = region["bbox"]

        if text:
            raw_texts.append(text)

        vehicle = find_related_vehicle(text_bbox, vehicles)

        if vehicle is None:
            continue

        vehicle_key = vehicle["bbox"]

        if vehicle_key not in vehicle_region_groups:
            vehicle_region_groups[vehicle_key] = {
                "vehicle": vehicle,
                "regions": []
            }

        vehicle_region_groups[vehicle_key]["regions"].append(region)

        plates = find_all_russian_plates(text, allow_split_tokens=False)

        for plate in plates:
            add_plate_entry(found_entries, plate, vehicle["bbox"])

        best_confidence = max(best_confidence, confidence)

    for group in vehicle_region_groups.values():
        vehicle_found = find_plates_from_regions(group["regions"])
        vehicle_found = remove_conflicting_regions_inside_one_vehicle(vehicle_found)

        for plate in vehicle_found:
            add_plate_entry(found_entries, plate, group["vehicle"]["bbox"])

    if len(get_not_ambiguous_plates(found_entries)) == 0:
        best_confidence = run_fallback_ocr_for_vehicles(
            image,
            vehicles,
            found_entries,
            raw_texts,
            best_confidence
        )

    return get_not_ambiguous_plates(found_entries), best_confidence, "\n".join(raw_texts)


def run_fallback_ocr_for_vehicles(image, vehicles, found_entries, raw_texts, best_confidence):
    for vehicle in vehicles:
        vehicle_crop = crop_vehicle_area(image, vehicle["bbox"])
        candidates = build_light_vehicle_fallback_candidates(vehicle_crop)
        vehicle_counts = {}

        for candidate in candidates:
            text, confidence = run_ocr(candidate)

            if text:
                raw_texts.append(text)

            for plate in find_all_russian_plates(text):
                compact = plate.replace(" ", "")

                if compact not in vehicle_counts:
                    vehicle_counts[compact] = {
                        "plate": plate,
                        "count": 0
                    }

                vehicle_counts[compact]["count"] += 1

            best_confidence = max(best_confidence, confidence)

        for plate in choose_frequent_plates(vehicle_counts):
            add_plate_entry(found_entries, plate, vehicle["bbox"])

    return best_confidence


def build_light_vehicle_fallback_candidates(vehicle_crop):
    candidates = []

    if vehicle_crop is None or vehicle_crop.size == 0:
        return candidates

    for candidate in get_plate_candidates(vehicle_crop)[:2]:
        candidates.append(candidate)

    height, width = vehicle_crop.shape[:2]

    lower_middle = vehicle_crop[
        int(height * 0.35):height,
        int(width * 0.08):int(width * 0.92)
    ]

    bottom_center = vehicle_crop[
        int(height * 0.45):height,
        int(width * 0.16):int(width * 0.84)
    ]

    for crop in [lower_middle, bottom_center]:
        if crop.size == 0:
            continue

        candidates.append(resize_for_ocr(crop, 1000))
        candidates.append(prepare_plate_image(crop))

    return candidates[:6]


def resize_for_ocr(image, target_width):
    height, width = image.shape[:2]

    if width >= target_width:
        return image

    scale = target_width / max(width, 1)

    return cv2.resize(
        image,
        None,
        fx=scale,
        fy=scale,
        interpolation=cv2.INTER_CUBIC
    )


def choose_frequent_plates(plate_counts):
    by_base = {}

    for compact, item in plate_counts.items():
        if len(compact) < 8:
            continue

        base = compact[:6]

        if base not in by_base:
            by_base[base] = []

        by_base[base].append(item)

    result = []

    for items in by_base.values():
        items = sorted(items, key=lambda item: item["count"], reverse=True)

        if len(items) == 1:
            result.append(items[0]["plate"])
            continue

        if items[0]["count"] > items[1]["count"]:
            result.append(items[0]["plate"])

    return result


def build_text_lines(regions):
    if len(regions) == 0:
        return []

    sorted_regions = sorted(
        regions,
        key=lambda item: (bbox_center_y(item["bbox"]), bbox_center_x(item["bbox"]))
    )

    lines = []

    for region in sorted_regions:
        cy = bbox_center_y(region["bbox"])
        placed = False

        for line in lines:
            if abs(cy - line["center_y"]) <= max(12, line["height"] * 0.75):
                line["regions"].append(region)
                line["center_y"] = sum(bbox_center_y(item["bbox"]) for item in line["regions"]) / len(line["regions"])
                line["height"] = max(line["height"], bbox_height(region["bbox"]))
                placed = True
                break

        if not placed:
            lines.append({
                "center_y": cy,
                "height": bbox_height(region["bbox"]),
                "regions": [region]
            })

    result = []

    for line in lines:
        line_regions = sorted(line["regions"], key=lambda item: bbox_center_x(item["bbox"]))
        text = " ".join(item["text"] for item in line_regions if item["text"])

        if text:
            result.append(text)

    return result


def build_vehicle_text(regions):
    sorted_regions = sorted(
        regions,
        key=lambda item: (bbox_center_y(item["bbox"]), bbox_center_x(item["bbox"]))
    )

    return " ".join(item["text"] for item in sorted_regions if item["text"])


def find_plates_from_regions(regions):
    found = []
    token_regions = []

    for region in regions:
        text = region["text"]

        for plate in find_all_russian_plates(text, allow_split_tokens=False):
            add_unique_plate(found, plate)

        normalized = normalize_ocr_text(text)

        for token in normalized.split():
            token_regions.append({
                "token": token,
                "text": text,
                "bbox": region["bbox"]
            })

    token_regions = sorted(
        token_regions,
        key=lambda item: (bbox_center_y(item["bbox"]), bbox_center_x(item["bbox"]))
    )

    for i, first_item in enumerate(token_regions):
        first = first_item["token"]

        if is_plate_base_token(first):
            base = normalize_plate_base(first)

            for second_item in token_regions:
                second = second_item["token"]

                if is_region_token(second) and is_region_near_base(first_item["bbox"], second_item["bbox"]):
                    add_unique_plate(found, convert_to_russian_format(base + second))

        if re.fullmatch(r"[17]\d{3}[EKMHOPCTYX]{2}", first):
            base = "A" + first[1:]

            for second_item in token_regions:
                second = second_item["token"]

                if is_region_token(second) and is_region_near_base(first_item["bbox"], second_item["bbox"]):
                    add_unique_plate(found, convert_to_russian_format(base + second))

        if re.fullmatch(r"\d{3}", first) and has_c_marker(first_item["text"]):
            for j, second_item in enumerate(token_regions):
                if i == j:
                    continue

                second = second_item["token"]

                if not re.fullmatch(rf"[{ALLOWED_LETTERS}]{{2}}", second):
                    continue

                if not are_tokens_close(first_item["bbox"], second_item["bbox"]):
                    continue

                for k, third_item in enumerate(token_regions):
                    if k == i or k == j:
                        continue

                    third = third_item["token"]

                    if is_region_token(third) and are_tokens_close(second_item["bbox"], third_item["bbox"]):
                        add_unique_plate(found, convert_to_russian_format("C" + first + second + third))

        if re.fullmatch(rf"[{ALLOWED_LETTERS}]\d{{3}}", first):
            for j, second_item in enumerate(token_regions):
                if i == j:
                    continue

                second = second_item["token"]

                if not re.fullmatch(rf"[{ALLOWED_LETTERS}]{{2}}", second):
                    continue

                if not are_tokens_close(first_item["bbox"], second_item["bbox"]):
                    continue

                for k, third_item in enumerate(token_regions):
                    if k == i or k == j:
                        continue

                    third = third_item["token"]

                    if is_region_token(third) and are_tokens_close(second_item["bbox"], third_item["bbox"]):
                        add_unique_plate(found, convert_to_russian_format(first + second + third))

        if re.fullmatch(r"[17]\d{3}", first):
            corrected_first = "A" + first[1:]

            for j, second_item in enumerate(token_regions):
                if i == j:
                    continue

                second = second_item["token"]

                if not re.fullmatch(r"[EKMHOPCTYX]{2}", second):
                    continue

                if not are_tokens_close(first_item["bbox"], second_item["bbox"]):
                    continue

                for k, third_item in enumerate(token_regions):
                    if k == i or k == j:
                        continue

                    third = third_item["token"]

                    if is_region_token(third) and are_tokens_close(second_item["bbox"], third_item["bbox"]):
                        add_unique_plate(found, convert_to_russian_format(corrected_first + second + third))

    return found


def is_plate_base_token(token):
    return re.fullmatch(rf"[{ALLOWED_LETTERS}]\d{{3}}[{ALLOWED_LETTERS}]{{2}}", token) is not None


def normalize_plate_base(token):
    if re.fullmatch(r"[17]\d{3}[EKMHOPCTYX]{2}", token):
        return "A" + token[1:]

    return token


def is_region_token(token):
    return re.fullmatch(r"\d{2,3}", token) is not None


def is_region_near_base(base_bbox, region_bbox):
    return are_tokens_close(base_bbox, region_bbox)


def are_tokens_close(left_bbox, right_bbox):
    lx1, ly1, lx2, ly2 = left_bbox
    rx1, ry1, rx2, ry2 = right_bbox

    left_cx = bbox_center_x(left_bbox)
    right_cx = bbox_center_x(right_bbox)
    vertical_gap = abs(bbox_center_y(left_bbox) - bbox_center_y(right_bbox))
    max_height = max(bbox_height(left_bbox), bbox_height(right_bbox))

    same_line = vertical_gap <= max(14, max_height * 0.85)

    if same_line:
        horizontal_gap = rx1 - lx2

        if right_cx >= left_cx and -max_height <= horizontal_gap <= max(90, bbox_width(left_bbox) * 0.85):
            return True

    below = ry1 >= ly1 and vertical_gap <= max(45, max_height * 2.4)
    horizontal_overlap = min(lx2, rx2) - max(lx1, rx1)
    min_width = min(bbox_width(left_bbox), bbox_width(right_bbox))

    if below and horizontal_overlap >= min_width * 0.25:
        return True

    return False


def bbox_center_x(bbox):
    x1, y1, x2, y2 = bbox
    return (x1 + x2) / 2


def bbox_center_y(bbox):
    x1, y1, x2, y2 = bbox
    return (y1 + y2) / 2


def bbox_height(bbox):
    x1, y1, x2, y2 = bbox
    return max(1, y2 - y1)


def bbox_width(bbox):
    x1, y1, x2, y2 = bbox
    return max(1, x2 - x1)


def run_ocr_regions(image):
    result = ocr.ocr(image)
    regions = []

    if not result:
        return regions

    for block in result:
        if not block:
            continue

        if isinstance(block, dict):
            rec_texts = block.get("rec_texts", [])
            rec_scores = block.get("rec_scores", [])
            rec_polys = block.get("rec_polys", None)
            rec_boxes = block.get("rec_boxes", None)

            for i, text in enumerate(rec_texts):
                confidence = float(rec_scores[i]) if i < len(rec_scores) else 0
                bbox = None

                if rec_polys is not None and i < len(rec_polys):
                    bbox = bbox_from_points(rec_polys[i])
                elif rec_boxes is not None and i < len(rec_boxes):
                    bbox = bbox_from_box(rec_boxes[i])

                if bbox is not None:
                    regions.append({
                        "text": str(text),
                        "confidence": confidence,
                        "bbox": bbox
                    })

            continue

        for line in block:
            if len(line) >= 2:
                bbox = bbox_from_points(line[0])
                text = line[1][0]
                confidence = float(line[1][1])

                regions.append({
                    "text": str(text),
                    "confidence": confidence,
                    "bbox": bbox
                })

    return regions


def bbox_from_points(points):
    xs = []
    ys = []

    for point in points:
        xs.append(float(point[0]))
        ys.append(float(point[1]))

    return (
        int(min(xs)),
        int(min(ys)),
        int(max(xs)),
        int(max(ys))
    )


def bbox_from_box(box):
    if len(box) >= 4:
        return (
            int(float(box[0])),
            int(float(box[1])),
            int(float(box[2])),
            int(float(box[3]))
        )

    return None


def find_related_vehicle(plate_bbox, vehicles):
    px1, py1, px2, py2 = plate_bbox
    pcx = (px1 + px2) / 2
    pcy = (py1 + py2) / 2

    best_vehicle = None
    best_area = 0

    for vehicle in vehicles:
        x1, y1, x2, y2 = expand_bbox(vehicle["bbox"], 0.12, 0.08, 0.20)

        inside = x1 <= pcx <= x2 and y1 <= pcy <= y2
        overlaps = bbox_iou(plate_bbox, (x1, y1, x2, y2)) > 0

        if inside or overlaps:
            area = vehicle["area"]

            if best_vehicle is None or area > best_area:
                best_vehicle = vehicle
                best_area = area

    return best_vehicle


def expand_bbox(bbox, pad_x_ratio, pad_top_ratio, pad_bottom_ratio):
    x1, y1, x2, y2 = bbox
    box_w = x2 - x1
    box_h = y2 - y1

    return (
        int(x1 - box_w * pad_x_ratio),
        int(y1 - box_h * pad_top_ratio),
        int(x2 + box_w * pad_x_ratio),
        int(y2 + box_h * pad_bottom_ratio)
    )


def run_candidates_for_vehicle(candidates, vehicle_found, raw_texts, best_confidence):
    for candidate in candidates:
        text, confidence = run_ocr(candidate)

        if text:
            raw_texts.append(text)

        for plate in find_all_russian_plates(text):
            add_unique_plate(vehicle_found, plate)

        best_confidence = max(best_confidence, confidence)

    return best_confidence


def add_plate_entry(entries, plate, bbox):
    compact = plate.replace(" ", "")

    if len(compact) < 8:
        return

    for entry in entries:
        if entry["compact"] == compact:
            return

    base = compact[:6]
    region = compact[6:]
    ambiguous = False

    for entry in entries:
        if entry["base"] == base and entry["region"] != region:
            if bbox_iou(entry["bbox"], bbox) >= 0.25:
                entry["ambiguous"] = True
                ambiguous = True

    entries.append({
        "plate": plate,
        "compact": compact,
        "base": base,
        "region": region,
        "bbox": bbox,
        "ambiguous": ambiguous
    })


def get_not_ambiguous_plates(entries):
    return [entry["plate"] for entry in entries if not entry["ambiguous"]]


def bbox_iou(a, b):
    ax1, ay1, ax2, ay2 = a
    bx1, by1, bx2, by2 = b

    ix1 = max(ax1, bx1)
    iy1 = max(ay1, by1)
    ix2 = min(ax2, bx2)
    iy2 = min(ay2, by2)

    inter_w = max(0, ix2 - ix1)
    inter_h = max(0, iy2 - iy1)
    intersection = inter_w * inter_h

    area_a = max(0, ax2 - ax1) * max(0, ay2 - ay1)
    area_b = max(0, bx2 - bx1) * max(0, by2 - by1)
    union = area_a + area_b - intersection

    if union <= 0:
        return 0

    return intersection / union


def remove_conflicting_regions_inside_one_vehicle(plates):
    regions_by_base = {}

    for plate in plates:
        compact = plate.replace(" ", "")

        if len(compact) < 8:
            continue

        base = compact[:6]
        region = compact[6:]

        if base not in regions_by_base:
            regions_by_base[base] = set()

        regions_by_base[base].add(region)

    result = []

    for plate in plates:
        compact = plate.replace(" ", "")
        base = compact[:6]

        if len(regions_by_base.get(base, set())) <= 1:
            result.append(plate)

    return result


def crop_vehicle_area(image, bbox):
    height, width = image.shape[:2]
    x1, y1, x2, y2 = bbox

    box_w = x2 - x1
    box_h = y2 - y1

    pad_x = int(box_w * 0.12)
    pad_top = int(box_h * 0.08)
    pad_bottom = int(box_h * 0.18)

    crop_x1 = max(0, x1 - pad_x)
    crop_y1 = max(0, y1 - pad_top)
    crop_x2 = min(width, x2 + pad_x)
    crop_y2 = min(height, y2 + pad_bottom)

    return image[crop_y1:crop_y2, crop_x1:crop_x2]


def build_strict_vehicle_ocr_candidates(vehicle_crop):
    candidates = []

    if vehicle_crop is None or vehicle_crop.size == 0:
        return candidates

    for candidate in get_plate_candidates(vehicle_crop):
        candidates.append(candidate)

    return prepare_ocr_candidates(candidates, max_items=4, target_width=900)


def build_far_vehicle_ocr_candidates(vehicle_crop):
    candidates = []

    if vehicle_crop is None or vehicle_crop.size == 0:
        return candidates

    height, width = vehicle_crop.shape[:2]

    lower_middle = vehicle_crop[
        int(height * 0.35):height,
        int(width * 0.08):int(width * 0.92)
    ]

    if lower_middle.size > 0:
        candidates.append(lower_middle)

    lower_half = vehicle_crop[int(height * 0.45):height, 0:width]

    if lower_half.size > 0:
        candidates.append(lower_half)

    bottom_center = vehicle_crop[
        int(height * 0.50):height,
        int(width * 0.20):int(width * 0.80)
    ]

    if bottom_center.size > 0:
        candidates.append(bottom_center)

    return prepare_ocr_candidates(candidates, max_items=5, target_width=1200)


def prepare_ocr_candidates(candidates, max_items, target_width):
    prepared = []


    for candidate in candidates:
        if candidate is None or candidate.size == 0:
            continue

        prepared.append(candidate)

        h, w = candidate.shape[:2]

        if w < target_width:
            scale = target_width / max(w, 1)
            enlarged = cv2.resize(
                candidate,
                None,
                fx=scale,
                fy=scale,
                interpolation=cv2.INTER_CUBIC
            )
            prepared.append(enlarged)

        prepared.append(prepare_plate_image(candidate))

    return prepared[:max_items]


def add_unique_plate(found, plate):
    if not plate:
        return

    normalized = plate.replace(" ", "")

    for existing in found:
        existing_normalized = existing.replace(" ", "")

        if existing_normalized == normalized:
            return

    found.append(plate)


def levenshtein_distance(a, b):
    if a == b:
        return 0

    if len(a) == 0:
        return len(b)

    if len(b) == 0:
        return len(a)

    dist = [[0 for _ in range(len(b) + 1)] for _ in range(len(a) + 1)]

    for i in range(len(a) + 1):
        dist[i][0] = i

    for j in range(len(b) + 1):
        dist[0][j] = j

    for i in range(1, len(a) + 1):
        for j in range(1, len(b) + 1):
            cost = 0 if a[i - 1] == b[j - 1] else 1

            dist[i][j] = min(
                dist[i - 1][j] + 1,
                dist[i][j - 1] + 1,
                dist[i - 1][j - 1] + cost
            )

    return dist[len(a)][len(b)]


def get_plate_candidates(image):
    return [candidate["image"] for candidate in get_plate_candidates_with_boxes(image)]


def get_plate_candidates_with_boxes(image):
    candidates = []

    resized = image.copy()
    height, width = image.shape[:2]
    scale_back = 1.0

    if width > 1600:
        scale = 1600 / width
        resized = cv2.resize(image, None, fx=scale, fy=scale)
        scale_back = 1.0 / scale

    gray = cv2.cvtColor(resized, cv2.COLOR_BGR2GRAY)
    gray = cv2.bilateralFilter(gray, 11, 17, 17)

    edges = cv2.Canny(gray, 40, 160)

    contours, _ = cv2.findContours(
        edges,
        cv2.RETR_EXTERNAL,
        cv2.CHAIN_APPROX_SIMPLE
    )

    for contour in contours:
        x, y, w, h = cv2.boundingRect(contour)

        if h == 0:
            continue

        aspect = w / h
        area = w * h

        if 1.6 <= aspect <= 7.0 and area > 350 and w > 30 and h > 10:
            pad_x = int(w * 0.25)
            pad_y = int(h * 0.60)

            x1 = max(0, x - pad_x)
            y1 = max(0, y - pad_y)
            x2 = min(resized.shape[1], x + w + pad_x)
            y2 = min(resized.shape[0], y + h + pad_y)

            crop = resized[y1:y2, x1:x2]

            if crop.size > 0:
                original_bbox = (
                    int(x1 * scale_back),
                    int(y1 * scale_back),
                    int(x2 * scale_back),
                    int(y2 * scale_back)
                )

                candidates.append({
                    "image": prepare_plate_image(crop),
                    "bbox": original_bbox,
                    "area": (x2 - x1) * (y2 - y1)
                })

    candidates = sorted(
        candidates,
        key=lambda item: item["area"],
        reverse=True
    )

    return candidates


def prepare_plate_image(crop):
    h, w = crop.shape[:2]

    if w < 350:
        scale = 350 / max(w, 1)
        crop = cv2.resize(
            crop,
            None,
            fx=scale,
            fy=scale,
            interpolation=cv2.INTER_CUBIC
        )

    gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)

    clahe = cv2.createCLAHE(
        clipLimit=2.5,
        tileGridSize=(8, 8)
    )

    gray = clahe.apply(gray)

    return cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)


def run_ocr(image):
    result = ocr.ocr(image)

    texts = []
    confidences = []

    if not result:
        return "", 0

    for block in result:
        if not block:
            continue

        if isinstance(block, dict):
            rec_texts = block.get("rec_texts", [])
            rec_scores = block.get("rec_scores", [])

            for text in rec_texts:
                texts.append(str(text))

            for score in rec_scores:
                confidences.append(float(score))

            continue

        for line in block:
            if len(line) >= 2:
                texts.append(line[1][0])
                confidences.append(float(line[1][1]))

    full_text = " ".join(texts)
    avg_confidence = sum(confidences) / len(confidences) if confidences else 0

    return full_text, avg_confidence


def find_all_russian_plates(raw_text, allow_split_tokens=True):
    if not raw_text:
        return []

    text = normalize_ocr_text(raw_text)
    tokens = text.split()
    original_tokens = re.sub(r"[^A-ZА-Яа-я0-9Ёё]+", " ", raw_text.upper()).split()

    result = []

    def try_add(raw_plate):
        raw_plate = normalize_ocr_text(raw_plate)
        raw_plate = re.sub(r"[^A-Z0-9]", "", raw_plate)
        raw_plate = fix_plate_chars_by_position(raw_plate)
        raw_plate = normalize_plate_region(raw_plate)

        if raw_plate is None:
            return

        if is_plate_text(raw_plate):
            plate = convert_to_russian_format(raw_plate)

            if plate not in result:
                result.append(plate)

    for token in tokens:
        try_add(token)

    if not allow_split_tokens:
        return result

    for i in range(len(tokens) - 1):
        first = tokens[i]
        second = tokens[i + 1]

        if (
            re.fullmatch(rf"[{ALLOWED_LETTERS}]\d{{3}}[{ALLOWED_LETTERS}]{{2}}", first)
            and re.fullmatch(r"\d{2,3}", second)
            and is_clean_region_token(original_tokens, i + 1)
        ):
            try_add(first + second)

        if (
            re.fullmatch(r"\d{2,3}", first)
            and re.fullmatch(rf"[{ALLOWED_LETTERS}]\d{{3}}[{ALLOWED_LETTERS}]{{2}}", second)
            and is_clean_region_token(original_tokens, i)
        ):
            try_add(second + first)

        if (
            re.fullmatch(r"[17]\d{3}[EKMHOPCTYX]{2}", first)
            and re.fullmatch(r"\d{2,3}", second)
            and is_clean_region_token(original_tokens, i + 1)
        ):
            try_add("A" + first[1:] + second)

    for i in range(len(tokens) - 2):
        part1 = tokens[i]
        part2 = tokens[i + 1]
        part3 = tokens[i + 2]

        if (
            re.fullmatch(rf"[{ALLOWED_LETTERS}]\d{{3}}", part1)
            and re.fullmatch(rf"[{ALLOWED_LETTERS}]{{2}}", part2)
            and re.fullmatch(r"\d{2,3}", part3)
            and is_clean_region_token(original_tokens, i + 2)
        ):
            try_add(part1 + part2 + part3)

        if (
            re.fullmatch(r"[17]\d{3}", part1)
            and re.fullmatch(r"[EKMHOPCTYX]{2}", part2)
            and re.fullmatch(r"\d{2,3}", part3)
            and is_clean_region_token(original_tokens, i + 2)
        ):
            try_add("A" + part1[1:] + part2 + part3)

        if (
            has_c_marker(raw_text)
            and re.fullmatch(r"\d{3}", part1)
            and re.fullmatch(rf"[{ALLOWED_LETTERS}]{{2}}", part2)
            and re.fullmatch(r"\d{2,3}", part3)
            and is_clean_region_token(original_tokens, i + 2)
        ):
            try_add("C" + part1 + part2 + part3)

    for i in range(len(tokens) - 3):
        part1 = tokens[i]
        part2 = tokens[i + 1]
        part3 = tokens[i + 2]
        part4 = tokens[i + 3]

        if (
            re.fullmatch(rf"[{ALLOWED_LETTERS}]", part1)
            and re.fullmatch(r"\d{3}", part2)
            and re.fullmatch(rf"[{ALLOWED_LETTERS}]{{2}}", part3)
            and re.fullmatch(r"\d{2,3}", part4)
            and is_clean_region_token(original_tokens, i + 3)
        ):
            try_add(part1 + part2 + part3 + part4)

    return result


def fix_plate_chars_by_position(value):
    if len(value) not in [8, 9]:
        return value

    chars = list(value)

    letter_fixes = {
        "0": "O",
        "8": "B",
        "1": "T",
        "7": "T"
    }

    digit_fixes = {
        "O": "0",
        "Q": "0",
        "D": "0",
        "B": "8",
        "S": "5",
        "Z": "7",
        "I": "1",
        "L": "1",
        "T": "7"
    }

    for index in [0, 4, 5]:
        chars[index] = letter_fixes.get(chars[index], chars[index])

    for index in [1, 2, 3]:
        chars[index] = digit_fixes.get(chars[index], chars[index])

    for index in range(6, len(chars)):
        chars[index] = digit_fixes.get(chars[index], chars[index])

    return "".join(chars)


def is_clean_region_token(original_tokens, index):
    if index < 0 or index >= len(original_tokens):
        return False

    token = original_tokens[index]
    return re.fullmatch(r"\d{2,3}", token) is not None


def normalize_ocr_text(text):
    text = text.upper()

    text = text.replace("\u2103", "C")
    text = text.replace("\u00b0C", "C")
    text = text.replace("\u00b0\u0421", "C")
    text = text.replace("\u00baC", "C")
    text = text.replace("\u00ba\u0421", "C")
    text = text.replace("\u02daC", "C")
    text = text.replace("\u02da\u0421", "C")

    text = text.replace("\u00b0", "C")
    text = text.replace("\u00ba", "C")
    text = text.replace("\u02da", "C")

    for old, new in COMMON_FIXES.items():
        text = text.replace(old, new)

    text = re.sub(r"[^A-Z0-9]+", " ", text)
    text = re.sub(r"\s+", " ", text).strip()

    return text


def has_c_marker(text):
    return any(marker in text for marker in ["\u2103", "\u00b0", "\u00ba", "\u02da"])


def is_plate_text(value):
    if len(value) not in [8, 9]:
        return False

    if value[0] not in ALLOWED_LETTERS:
        return False

    if not value[1:4].isdigit():
        return False

    if value[4] not in ALLOWED_LETTERS:
        return False

    if value[5] not in ALLOWED_LETTERS:
        return False

    if not value[6:].isdigit():
        return False

    if value[6:] not in VALID_REGION_CODES:
        return False

    return True


def normalize_plate_region(value):
    if len(value) not in [8, 9]:
        return value

    if not is_plate_shape_without_region_check(value):
        return value

    base = value[:6]
    region = value[6:]

    if region in VALID_REGION_CODES:
        return value

    for fixed_region in build_region_fix_candidates(region):
        if fixed_region in VALID_REGION_CODES:
            return base + fixed_region

    return None


def is_plate_shape_without_region_check(value):
    if value[0] not in ALLOWED_LETTERS:
        return False

    if not value[1:4].isdigit():
        return False

    if value[4] not in ALLOWED_LETTERS:
        return False

    if value[5] not in ALLOWED_LETTERS:
        return False

    if not value[6:].isdigit():
        return False

    return True


def build_region_fix_candidates(region):
    candidates = []

    replacements = {
        "2": "7",
        "1": "7",
        "0": "9",
        "5": "6"
    }

    changed_all = "".join(replacements.get(char, char) for char in region)

    if changed_all != region:
        candidates.append(changed_all)

    for index, char in enumerate(region):
        if char in replacements:
            fixed = region[:index] + replacements[char] + region[index + 1:]

            if fixed not in candidates:
                candidates.append(fixed)

    return candidates


def convert_to_russian_format(plate):
    result = ""

    for char in plate:
        result += LATIN_TO_CYRILLIC.get(char, char)

    if len(result) > 6:
        result = result[:6] + " " + result[6:]

    return result


if __name__ == "__main__":
    uvicorn.run(app, host="127.0.0.1", port=8000)
