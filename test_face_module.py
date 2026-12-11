import cv2
import os
import time
from face_module import FaceRecognizer
from face_module.models.facenet import get_embedding
from face_module.vision.detector import detect_faces
from face_module.db.preprocess import crop_face

DB_PATH = "database"


def ensure_dir(path):
  os.makedirs(path, exist_ok=True)


def draw_results(frame, results):
  for r in results:
    x1, y1, x2, y2 = r["bbox"]

    if r["label"] == "FRIEND":
      color = (0, 255, 0)
    elif r["label"] == "FOE":
      color = (0, 0, 255)
    else:
      color = (0, 255, 255)

    text = f'{r["label"]}  C:{r["confidence"]:.2f}  R:{r["risk"]:.2f}'

    cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
    cv2.putText(
      frame,
      text,
      (x1, y1 - 8),
      cv2.FONT_HERSHEY_SIMPLEX,
      0.55,
      color,
      2,
      cv2.LINE_AA
    )


def enroll_face(frame, face_bbox):
  x1, y1, x2, y2 = face_bbox
  face = frame[y1:y2, x1:x2]

  if face.size == 0:
    print("❌ Invalid face crop")
    return False

  name = input("Enter name: ").strip()
  role = input("Type 'friend' or 'foe': ").strip().lower()

  if role not in ["friend", "foe"]:
    print("❌ Invalid role")
    return False

  person_dir = os.path.join(DB_PATH, role, name)
  ensure_dir(person_dir)

  filename = f"{int(time.time())}.jpg"
  save_path = os.path.join(person_dir, filename)

  cv2.imwrite(save_path, face)
  print(f"✅ Saved to {save_path}")
  return True


def main():
  recognizer = FaceRecognizer(DB_PATH)

  cap = cv2.VideoCapture(0)
  if not cap.isOpened():
    print("❌ Camera not available")
    return

  print("📷 Face module test with enrollment")
  print("➡ Press 's' to enroll UNKNOWN face")
  print("➡ Press 'q' to quit")

  last_faces = []

  while True:
    ret, frame = cap.read()
    if not ret:
      break

    results = recognizer.process_frame(frame)
    draw_results(frame, results)

    cv2.imshow("face_module enrollment test", frame)

    key = cv2.waitKey(1) & 0xFF

    # cache faces for enrollment
    last_faces = results

    if key == ord("s"):
      unknowns = [r for r in last_faces if r["label"] == "UNKNOWN"]
      if not unknowns:
        print("⚠ No UNKNOWN face to enroll")
        continue

      # take the first unknown face
      face = unknowns[0]
      success = enroll_face(frame, face["bbox"])

      if success:
        print("🔄 Reloading database...")
        recognizer = FaceRecognizer(DB_PATH)

    elif key == ord("q"):
      break

  cap.release()
  cv2.destroyAllWindows()


if __name__ == "__main__":
  main()