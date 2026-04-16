import cv2
import mediapipe as mp
import numpy as np
import time
import urllib.request, os

from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision
from mediapipe.tasks.python.vision import HandLandmarker, HandLandmarkerOptions

MODEL_PATH = "hand_landmarker.task"
MODEL_URL  = "https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/latest/hand_landmarker.task"
if not os.path.exists(MODEL_PATH):
    print("Downloading MediaPipe hand model (~5 MB)...")
    urllib.request.urlretrieve(MODEL_URL, MODEL_PATH)
    print("Download complete!")

COLORS = {
    "Red":    (60,  60,  220),
    "Blue":   (210, 130,  50),
    "Green":  (50,  160,  50),
    "Orange": (30,  160, 220),
    "Pink":   (180, 80,  200),
    "Purple": (200, 120, 120),
    "Black":  (30,   30,  30),
    "White":  (255, 255, 255),
}
BRUSH_COLOR  = COLORS["Red"]
BRUSH2_COLOR = COLORS["Blue"]
BRUSH_THICK  = 6
ERASE_THICK  = 50

TOOLBAR_H  = 60
SWATCH_W   = 70
SWATCH_PAD = 8

canvas         = None
strokes        = []
cur_stroke     = None
prev_pt        = None
DEBOUNCE       = 0.20
gesture_prev   = None
gesture_t      = 0

SMOOTH_N       = 12
pt_buffer      = []
pan_prev_pt    = None
pan_selected   = None
zoom_prev_dist = None
zoom_level     = 1.0
zoom_buffer    = []

def smooth_point(pt):
    pt_buffer.append(pt)
    if len(pt_buffer) > SMOOTH_N:
        pt_buffer.pop(0)
    x = int(sum(p[0] for p in pt_buffer) / len(pt_buffer))
    y = int(sum(p[1] for p in pt_buffer) / len(pt_buffer))
    return (x, y)

def smooth_zoom(delta):
    zoom_buffer.append(delta)
    if len(zoom_buffer) > 6:
        zoom_buffer.pop(0)
    return sum(zoom_buffer) / len(zoom_buffer)

CONNECTIONS = [
    (0,1),(1,2),(2,3),(3,4),
    (0,5),(5,6),(6,7),(7,8),
    (0,9),(9,10),(10,11),(11,12),
    (0,13),(13,14),(14,15),(15,16),
    (0,17),(17,18),(18,19),(19,20),
    (5,9),(9,13),(13,17),
]

def draw_landmarks_manual(frame, pts):
    for a, b in CONNECTIONS:
        cv2.line(frame, pts[a], pts[b], (100,100,100), 1)
    for pt in pts:
        cv2.circle(frame, pt, 3, (200,200,200), -1)

def landmarks_to_px(lm_list, w, h):
    return [(int(lm.x * w), int(lm.y * h)) for lm in lm_list]

def finger_states(pts):
    tips = [4, 8, 12, 16, 20]
    pip  = [3, 6, 10, 14, 18]
    thumb  = pts[tips[0]][0] < pts[pip[0]][0]
    others = [pts[tips[i]][1] < pts[pip[i]][1] for i in range(1, 5)]
    return {
        "thumb":  thumb,
        "index":  others[0],
        "middle": others[1],
        "ring":   others[2],
        "pinky":  others[3],
    }

def classify_gesture(pts):
    f  = finger_states(pts)
    up = sum([f["index"], f["middle"], f["ring"], f["pinky"]])

    dist_pinch = np.linalg.norm(np.array(pts[4]) - np.array(pts[8]))
    if dist_pinch < 38:
        return "pinch"

    mcp = [5, 9, 13, 17]
    all_curled = all(pts[tips][1] > pts[mcp[i]][1]
                     for i, tips in enumerate([8,12,16,20]))
    if all_curled and not f["thumb"]:
        return "fist"

    if not f["index"] and not f["middle"] and not f["ring"] and not f["pinky"]:
        if f["thumb"]: return "thumb_only"
        return "fist"

    if f["index"] and not f["middle"]:
        return "index_up"

    if f["index"] and f["middle"] and not f["ring"] and not f["pinky"]:
        return "two_fingers"

    if f["index"] and f["middle"] and f["ring"] and not f["pinky"]:
        return "three_fingers"

    if up == 4:
        if f["thumb"]: return "open_hand"
        return "four_fingers"

    if all(f.values()):
        return "open_hand"

    return "unknown"

def init_canvas(h, w):
    return np.zeros((h, w, 4), dtype=np.uint8)

def overlay_canvas_zoomed(frame, canvas, zoom):
    fh, fw = frame.shape[:2]
    ch, cw = canvas.shape[:2]
    new_w  = int(cw * zoom)
    new_h  = int(ch * zoom)
    if new_w < 1 or new_h < 1:
        return
    zoomed = cv2.resize(canvas, (new_w, new_h), interpolation=cv2.INTER_LINEAR)
    x1 = max(0, (new_w - fw) // 2)
    y1 = max(0, (new_h - fh) // 2)
    crop = zoomed[y1:y1+fh, x1:x1+fw]
    ch2, cw2 = crop.shape[:2]
    alpha = crop[:ch2, :cw2, 3:4] / 255.0
    rgb   = crop[:ch2, :cw2, :3]
    roi   = frame[:ch2, :cw2]
    frame[:ch2, :cw2] = (roi * (1 - alpha) + rgb * alpha).astype(np.uint8)

def commit_stroke(strokes, cur_stroke):
    if cur_stroke and len(cur_stroke["pts"]) > 1:
        strokes.append(cur_stroke.copy())
    return None

def redraw_canvas(canvas, strokes):
    canvas[:] = 0
    for s in strokes:
        pts   = s["pts"]
        color = s["color"]
        thick = s["thick"]
        for i in range(1, len(pts)):
            cv2.line(canvas, pts[i-1], pts[i], (*color, 255), thick)

def erase_at(canvas, strokes, center, radius):
    cv2.circle(canvas, center, radius, (0,0,0,0), -1)
    new_strokes = []
    for s in strokes:
        kept = [pt for pt in s["pts"]
                if np.linalg.norm(np.array(pt) - np.array(center)) > radius]
        if len(kept) > 1:
            new_strokes.append({"pts": kept, "color": s["color"], "thick": s["thick"]})
    strokes.clear()
    strokes.extend(new_strokes)
    redraw_canvas(canvas, strokes)

def save_frame(frame):
    fname = f"air_sketch_{int(time.time())}.png"
    cv2.imwrite(fname, frame)
    print(f"[Saved] {fname}")
    return fname

def draw_toolbar(frame, sel1, sel2, zoom):
    h, w = frame.shape[:2]
    cv2.rectangle(frame, (0,0), (w, TOOLBAR_H), (30,30,30), -1)
    x = SWATCH_PAD
    for name, bgr in COLORS.items():
        cv2.rectangle(frame, (x,8), (x+SWATCH_W-SWATCH_PAD, TOOLBAR_H-8), bgr, -1)
        if bgr == sel1:
            cv2.rectangle(frame, (x-2,6), (x+SWATCH_W-SWATCH_PAD+2, TOOLBAR_H-6), (255,255,255), 2)
            cv2.putText(frame, "1", (x+2,24), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255,255,255), 1)
        if bgr == sel2:
            cv2.rectangle(frame, (x-2,6), (x+SWATCH_W-SWATCH_PAD+2, TOOLBAR_H-6), (180,180,50), 2)
            cv2.putText(frame, "2", (x+SWATCH_W-20,24), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255,255,255), 1)
        cv2.putText(frame, name, (x+2,TOOLBAR_H-12), cv2.FONT_HERSHEY_SIMPLEX, 0.35, (220,220,220), 1)
        x += SWATCH_W
    cv2.putText(frame, f"Zoom:{zoom:.1f}x", (w-90, TOOLBAR_H-18),
                cv2.FONT_HERSHEY_SIMPLEX, 0.45, (220,220,220), 1)

def swatch_hit(px, py):
    if py > TOOLBAR_H: return None
    x = SWATCH_PAD
    for name, bgr in COLORS.items():
        if x <= px <= x+SWATCH_W-SWATCH_PAD:
            return name, bgr
        x += SWATCH_W
    return None

result_holder = {"result": None}

def on_result(result, output_image, timestamp_ms):
    result_holder["result"] = result

base_options = mp_python.BaseOptions(model_asset_path=MODEL_PATH)
options = HandLandmarkerOptions(
    base_options=base_options,
    running_mode=vision.RunningMode.LIVE_STREAM,
    num_hands=2,
    min_hand_detection_confidence=0.6,
    min_hand_presence_confidence=0.6,
    min_tracking_confidence=0.6,
    result_callback=on_result,
)
landmarker = HandLandmarker.create_from_options(options)

def main():
    global canvas, cur_stroke, prev_pt, gesture_prev, gesture_t
    global BRUSH_COLOR, BRUSH2_COLOR, pan_prev_pt, pan_selected
    global zoom_prev_dist, zoom_level

    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("Cannot open webcam.")
        return

    ret, frame = cap.read()
    if not ret:
        print("Cannot read webcam.")
        return

    h, w   = frame.shape[:2]
    canvas = init_canvas(h, w)

    status_msg  = "Ready  |  Q to quit"
    status_time = time.time()
    ts          = 0

    print("Air Sketch running — press Q to quit.")

    while True:
        ret, frame = cap.read()
        if not ret: break

        frame = cv2.flip(frame, 1)
        ts   += 33

        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB,
                            data=cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
        landmarker.detect_async(mp_image, ts)

        gesture = "none"
        now     = time.time()

        res = result_holder["result"]
        if res and res.hand_landmarks:
            lm_list = res.hand_landmarks[0]
            pts     = landmarks_to_px(lm_list, w, h)
            draw_landmarks_manual(frame, pts)

            # ── Two hand zoom ─────────────────────────────────────────────────
            if len(res.hand_landmarks) == 2:
                pts2   = landmarks_to_px(res.hand_landmarks[1], w, h)
                draw_landmarks_manual(frame, pts2)
                wrist1 = pts[0]
                wrist2 = pts2[0]
                dist   = np.linalg.norm(np.array(wrist1) - np.array(wrist2))
                if zoom_prev_dist is not None:
                    raw_delta    = dist - zoom_prev_dist
                    smooth_delta = smooth_zoom(raw_delta)
                    if abs(smooth_delta) > 1:
                        zoom_level  = max(0.5, min(4.0, zoom_level + smooth_delta * 0.002))
                        status_msg  = f"Zoom: {zoom_level:.1f}x"
                        status_time = now
                zoom_prev_dist = dist
                cv2.putText(frame, "Zoom mode", (w//2-50, TOOLBAR_H+30),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, (100,220,255), 2)
            else:
                zoom_prev_dist = None
                zoom_buffer.clear()

            raw_g = classify_gesture(pts)
            if raw_g != gesture_prev:
                gesture_prev = raw_g
                gesture_t    = now
                pt_buffer.clear()
            if now - gesture_t >= DEBOUNCE:
                gesture = raw_g

            tip_pt = smooth_point(pts[8])

            if gesture == "open_hand":
                hit = swatch_hit(tip_pt[0], tip_pt[1])
                if hit:
                    name, bgr   = hit
                    BRUSH_COLOR = bgr
                    status_msg  = f"Color 1 -> {name}"
                    status_time = now
                cv2.circle(frame, tip_pt, 14, (255,255,255), 2)
                cv2.circle(frame, tip_pt, 4,  (255,255,255), -1)
                prev_pt      = None
                pan_prev_pt  = None
                pan_selected = None
                cur_stroke   = commit_stroke(strokes, cur_stroke)

            elif gesture == "index_up":
                pt = tip_pt
                if pt[1] > TOOLBAR_H:
                    if cur_stroke is None:
                        cur_stroke = {"pts": [], "color": BRUSH_COLOR, "thick": BRUSH_THICK}
                    if prev_pt:
                        cv2.line(canvas, prev_pt, pt, (*BRUSH_COLOR, 255), BRUSH_THICK)
                        cur_stroke["pts"].append(pt)
                    else:
                        cur_stroke["pts"].append(pt)
                    prev_pt = pt
                pan_prev_pt  = None
                pan_selected = None
                cv2.circle(frame, tip_pt, 8, BRUSH_COLOR, -1)

            elif gesture == "two_fingers":
                pt = tip_pt
                if pt[1] > TOOLBAR_H:
                    if cur_stroke is None:
                        cur_stroke = {"pts": [], "color": BRUSH2_COLOR, "thick": BRUSH_THICK}
                    if prev_pt:
                        cv2.line(canvas, prev_pt, pt, (*BRUSH2_COLOR, 255), BRUSH_THICK)
                        cur_stroke["pts"].append(pt)
                    else:
                        cur_stroke["pts"].append(pt)
                    prev_pt = pt
                pan_prev_pt  = None
                pan_selected = None
                cv2.circle(frame, pts[12], 8, BRUSH2_COLOR, -1)

            elif gesture == "fist":
                cur_stroke   = commit_stroke(strokes, cur_stroke)
                prev_pt      = None
                pan_prev_pt  = None
                pan_selected = None
                ep = pts[9]
                erase_at(canvas, strokes, ep, ERASE_THICK)
                cv2.circle(frame, ep, ERASE_THICK, (200,200,200), 2)
                cv2.putText(frame, "Erasing", (ep[0]-30, ep[1]-55),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200,200,200), 1)

            elif gesture == "pinch":
                cur_stroke = commit_stroke(strokes, cur_stroke)
                prev_pt    = None
                mid_pt = ((pts[4][0]+pts[8][0])//2, (pts[4][1]+pts[8][1])//2)
                if pan_prev_pt is None:
                    best_idx  = None
                    best_dist = 60
                    for i, s in enumerate(strokes):
                        for p in s["pts"]:
                            d = np.linalg.norm(np.array(p) - np.array(mid_pt))
                            if d < best_dist:
                                best_dist = d
                                best_idx  = i
                    pan_selected = best_idx
                elif pan_selected is not None:
                    dx = int((mid_pt[0] - pan_prev_pt[0]) * 0.7)
                    dy = int((mid_pt[1] - pan_prev_pt[1]) * 0.7)
                    strokes[pan_selected]["pts"] = [
                        (p[0]+dx, p[1]+dy) for p in strokes[pan_selected]["pts"]
                    ]
                    redraw_canvas(canvas, strokes)
                pan_prev_pt = mid_pt
                cv2.circle(frame, mid_pt, 10, (255,220,50), 2)
                label = "Grabbed!" if pan_selected is not None else "Nothing nearby"
                cv2.putText(frame, label, (mid_pt[0]-40, mid_pt[1]-20),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255,220,50), 1)

            elif gesture == "three_fingers":
                cur_stroke   = commit_stroke(strokes, cur_stroke)
                prev_pt      = None
                pan_prev_pt  = None
                pan_selected = None
                cv2.circle(frame, tip_pt, 10, (180,180,180), 2)

            elif gesture == "four_fingers":
                cur_stroke   = commit_stroke(strokes, cur_stroke)
                prev_pt      = None
                pan_prev_pt  = None
                pan_selected = None
                if strokes:
                    strokes.pop()
                    redraw_canvas(canvas, strokes)
                    status_msg  = "Undo!"
                    status_time = now

            elif gesture == "thumb_only":
                cur_stroke   = commit_stroke(strokes, cur_stroke)
                prev_pt      = None
                pan_prev_pt  = None
                pan_selected = None
                strokes.clear()
                canvas[:] = 0
                zoom_level  = 1.0
                status_msg  = "Cleared!"
                status_time = now

            else:
                pan_prev_pt  = None
                pan_selected = None
                cur_stroke   = commit_stroke(strokes, cur_stroke)
                prev_pt      = None
        else:
            cur_stroke     = commit_stroke(strokes, cur_stroke)
            prev_pt        = None
            pan_prev_pt    = None
            pan_selected   = None
            zoom_prev_dist = None
            zoom_buffer.clear()

        overlay_canvas_zoomed(frame, canvas, zoom_level)
        draw_toolbar(frame, BRUSH_COLOR, BRUSH2_COLOR, zoom_level)

        cv2.putText(frame, f"Gesture: {gesture}", (w-230, TOOLBAR_H+28),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (220,220,220), 1)

        if now - status_time < 2.5:
            cv2.putText(frame, status_msg, (12, h-16),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.65, (80,220,120), 2)

        legend = [
            "[1finger] draw   [2finger] color2   [open] cursor",
            "[fist] erase   [pinch] grab+move   [4] undo   [thumb] clear   [2hands] zoom",
        ]
        for i, line in enumerate(legend):
            cv2.putText(frame, line, (10, h-44+i*22),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.38, (160,160,160), 1)

        cv2.imshow("Air Sketch", frame)
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()
    landmarker.close()

if __name__ == "__main__":
    main()