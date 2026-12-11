import cv2
import time
from pose_module.pose_module import PoseModule

MODEL_PATH = "pose_module/model/movenet_thunder.tflite"
pose = PoseModule(MODEL_PATH)
cap = cv2.VideoCapture(0)
person_id = 1
FONT = cv2.FONT_HERSHEY_SIMPLEX
# MoveNet keypoint indices
KEYPOINT_DICT = {
    "nose": 0,
    "left_shoulder": 5,
    "right_shoulder": 6,
    "left_elbow": 7,
    "right_elbow": 8,
    "left_wrist": 9,
    "right_wrist": 10,
    "left_hip": 11,
    "right_hip": 12,
    "left_knee": 13,
    "right_knee": 14,
    "left_ankle": 15,
    "right_ankle": 16,
}

# Skeleton edges (pairs of joints)
SKELETON = [
    ("left_shoulder", "right_shoulder"),
    ("left_shoulder", "left_elbow"),
    ("left_elbow", "left_wrist"),
    ("right_shoulder", "right_elbow"),
    ("right_elbow", "right_wrist"),
    ("left_shoulder", "left_hip"),
    ("right_shoulder", "right_hip"),
    ("left_hip", "right_hip"),
    ("left_hip", "left_knee"),
    ("left_knee", "left_ankle"),
    ("right_hip", "right_knee"),
    ("right_knee", "right_ankle"),
]

def draw_text(img, text, x, y, color=(255, 255, 255), scale=0.6):
    cv2.putText(
        img, text, (x, y),
        FONT, scale, color, 2, cv2.LINE_AA
    )

def draw_rule(img, label, active, x, y):
    symbol = "✔" if active else "✖"
    color = (0, 0, 255) if active else (150, 150, 150)
    draw_text(img, f"{symbol} {label}", x, y, color)

def draw_skeleton(frame, keypoints, conf_thresh=0.4):
    h, w, _ = frame.shape
    kp = keypoints[0][0]  # [17, 3]

    # Draw joints
    for name, idx in KEYPOINT_DICT.items():
        y, x, conf = kp[idx]
        if conf > conf_thresh:
            cx, cy = int(x * w), int(y * h)
            cv2.circle(frame, (cx, cy), 4, (0, 255, 255), -1)

    # Draw bones
    for joint_a, joint_b in SKELETON:
        idx_a = KEYPOINT_DICT[joint_a]
        idx_b = KEYPOINT_DICT[joint_b]

        y1, x1, c1 = kp[idx_a]
        y2, x2, c2 = kp[idx_b]

        if c1 > conf_thresh and c2 > conf_thresh:
            p1 = (int(x1 * w), int(y1 * h))
            p2 = (int(x2 * w), int(y2 * h))
            cv2.line(frame, p1, p2, (255, 0, 0), 2)

while True:
    ret, frame = cap.read()
    if not ret:
        break

    timestamp = time.time()
    output = pose.process_frame(frame, timestamp, person_id)

    pose_risk = output["pose_risk"]
    persistence = output["persistence_time"]
    rules = output["pose_features"]

    # ----- risk label & color -----
    if pose_risk > 3.0:
        risk_label = "HIGH"
        risk_color = (0, 0, 255)
    elif pose_risk > 1.5:
        risk_label = "MEDIUM"
        risk_color = (0, 165, 255)
    else:
        risk_label = "LOW"
        risk_color = (0, 255, 0)

    # ----- overlay text -----
    y = 30
    draw_text(frame, f"POSE RISK: {risk_label} ({pose_risk:.2f})", 20, y, risk_color, 0.8)

    y += 30
    draw_text(frame, f"Persistence: {persistence:.2f}s", 20, y)

    y += 40
    draw_text(frame, "RULES", 20, y, (255, 255, 0), 0.7)

    y += 30
    draw_rule(frame, "Hands Bent Above Shoulders", rules["hands_bent_above_shoulders"], 20, y)
    y += 25
    draw_rule(frame, "Forward Leaning", rules["forward_leaning"], 20, y)
    y += 25
    draw_rule(frame, "Crouch Tactical", rules["crouch_tactical"], 20, y)
    y += 25
    draw_rule(frame, "Sudden Motion", rules["sudden_motion"], 20, y)

    draw_skeleton(frame, output["keypoints"])
    # ----- show frame -----
    cv2.imshow("Pose Module - Rule Debug View", frame)

    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

cap.release()
cv2.destroyAllWindows()