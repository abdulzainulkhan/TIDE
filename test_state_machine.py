import cv2
import time

# ---- modules ----
from pose_module.pose_module import PoseModule
from face_module import FaceRecognizer
from threat_scorer.threat_module import ThreatModule
from state_machine.state_machine import StateMachine

# ---- helpers (skeleton draw) ----
from test_pose_module import draw_skeleton   # reuse your working function

# ---- init modules ----
pose = PoseModule(model_path="pose_module/model/movenet_thunder.tflite")
face = FaceRecognizer(db_path="database")
threat = ThreatModule()
state_machine = StateMachine()

cap = cv2.VideoCapture(0)
FONT = cv2.FONT_HERSHEY_SIMPLEX

print("""
Controls:
  q → Quit
  r → Reset system
  f → FIRE (simulate)
  i → IGNORE (simulate)
""")

def draw_face_box(frame, bbox, label):
  if bbox is None:
    return

  x1, y1, x2, y2 = map(int, bbox)

  color = (0, 255, 0)
  if label == "THREAT":
    color = (0, 0, 255)
  elif label == "UNKNOWN":
    color = (0, 255, 255)

  cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
  cv2.putText(frame, label, (x1, y1 - 10), FONT, 0.6, color, 2)


def draw_info_panel(frame, state_data):
  y = 30
  for text in [
    f"STATE: {state_data['state']}",
    f"THREAT SCORE: {state_data['threat_score']:.2f}",
    f"CONTROLS ENABLED: {state_data['controls_enabled']}",
  ]:
    cv2.putText(frame, text, (10, y), FONT, 0.6, (255, 255, 255), 2)
    y += 30


# ---- main loop ----
while True:
  ret, frame = cap.read()
  if not ret:
    break

  timestamp = time.time()

  # ---- perception ----
  pose_out = pose.process_frame(frame, timestamp, person_id=0)
  face_out = face.process_frame(frame)

  # ---- threat fusion ----
  threat_data = threat.update(face_out, pose_out)

  # ---- user input ----
  key = cv2.waitKey(1) & 0xFF
  user_action = None

  if key == ord('q'):
    break
  elif key == ord('r'):
    state_machine._reset()
    print("[RESET] System reset")
  elif key == ord('f'):
    user_action = "FIRE"
    print("[ACTION] FIRE")
  elif key == ord('i'):
    user_action = "IGNORE"
    print("[ACTION] IGNORE")

  # ---- state machine ----
  state_data = state_machine.update(
    threat_data=threat_data,
    user_action=user_action
  )

  # ---- draw outputs ----
  if state_data["pose_keypoints"] is not None:
    draw_skeleton(frame, state_data["pose_keypoints"])

  draw_face_box(frame, state_data["face_bbox"], threat_data.get("face_label"))
  draw_info_panel(frame, state_data)

  cv2.imshow("AI Turret System – State Machine Test", frame)

cap.release()
cv2.destroyAllWindows()
