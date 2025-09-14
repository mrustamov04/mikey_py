import cv2
import time
import csv
import numpy as np
import mediapipe as mp


CAM_INDEX = 0
FRAME_SIZE = (960, 540)   # downscale for speed; None to keep native
SHOW_FPS   = True
LOG_CSV    = False        # set True to log landmarks to pose_log.csv



mp_pose = mp.solutions.pose
mp_draw = mp.solutions.drawing_utils
mp_styles = mp.solutions.drawing_styles

# Pose arguments:
# model_complexity: 0 (lite), 1 (full), 2 (heavy). 1 is a good default.
pose = mp_pose.Pose(
    static_image_mode=False,
    model_complexity=1,
    enable_segmentation=False,
    smooth_landmarks=True,
    min_detection_confidence=0.5,
    min_tracking_confidence=0.5
)

# --- Angle helpers ---
def angle_deg(a, b, c, use_z=False):
    """Angle ABC in degrees. a,b,c are (x,y[,z])."""
    va = np.array(a) - np.array(b)
    vc = np.array(c) - np.array(b)
    if not use_z:
        va = va[:2]; vc = vc[:2]
    na, nc = np.linalg.norm(va), np.linalg.norm(vc)
    if na < 1e-6 or nc < 1e-6: return 0.0
    cosang = np.clip(np.dot(va, vc) / (na*nc), -1.0, 1.0)
    return float(np.degrees(np.arccos(cosang)))

def angle_to_vertical(hip, ear):
    """Angle between vector (ear->hip) and vertical. 0° = upright."""
    v = np.array(hip[:2]) - np.array(ear[:2])
    # vertical unit vector pointing down (image y grows downward)
    vert = np.array([0.0, 1.0])
    nv = np.linalg.norm(v)
    if nv < 1e-6: return 0.0
    cosang = np.clip(np.dot(v/ nv, vert), -1.0, 1.0)
    return float(np.degrees(np.arccos(cosang)))

# Map names -> indices for readability (MediaPipe PoseLandmark)
def idx_map(mp_pose):
    return {lm.name: lm.value for lm in mp_pose.PoseLandmark}

class SquatCoach:
    def __init__(self, landmark_idx, side="RIGHT"):
        self.I = landmark_idx
        self.side = side  # "RIGHT" or "LEFT"
        self.state = "TOP"   # TOP or DOWN
        self.reps = 0
        # thresholds (tune as needed)
        self.TOP_ANGLE = 165.0
        self.BOTTOM_ANGLE = 95.0
        self.MAX_TORSO_TILT = 35.0   # deg from vertical
        self.MAX_KNEE_CAVE = 0.06    # knee.x inside ankle.x by >6% of frame width

    def _p(self, lms, name):
        return lms[self.I[name]]

    def update(self, lms, frame_w, frame_h):
        """lms: (33,4) array -> columns x_px, y_px, z_rel, visibility."""
        side = self.side
        hip   = self._p(lms, f"{side}_HIP")
        knee  = self._p(lms, f"{side}_KNEE")
        ankle = self._p(lms, f"{side}_ANKLE")
        heel  = self._p(lms, f"{side}_HEEL")
        foot  = self._p(lms, f"{side}_FOOT_INDEX")
        shoulder = self._p(lms, f"{side}_SHOULDER")
        ear   = self._p(lms, f"{side}_EAR")

        # Basic visibility check
        if min(hip[3], knee[3], ankle[3], shoulder[3], ear[3]) < 0.2:
            return self.reps, "Move into frame", float("nan"), float("nan"), False, False


        # Main angles
        knee_ang = angle_deg(hip[:2], knee[:2], ankle[:2])
        torso_tilt = angle_to_vertical(hip, ear)

        # Depth signals
        hip_below_knee = hip[1] > knee[1]  # larger y == lower on the image
        hit_depth = (knee_ang < self.BOTTOM_ANGLE) or hip_below_knee

        # Knee tracking (valgus): is knee significantly inside ankle?
        # Normalize x offsets by frame width for a scale-free threshold
        knee_cave = (knee[0] - ankle[0]) < - self.MAX_KNEE_CAVE * frame_w

        # Rep state machine
        cue = ""
        if self.state == "TOP":
            if hit_depth:
                self.state = "DOWN"
        elif self.state == "DOWN":
            if knee_ang > self.TOP_ANGLE:
                self.state = "TOP"
                self.reps += 1
                # Post-rep form checks (from bottom trajectory)
                if not hit_depth:
                    cue = "Go deeper"
                elif torso_tilt > self.MAX_TORSO_TILT:
                    cue = "Keep chest up"
                elif knee_cave:
                    cue = "Push knees out"
                else:
                    cue = "Nice rep!"

        # Real-time coaching during movement
        if not cue:
            if not hit_depth and self.state == "DOWN":
                cue = "Go deeper"
            elif torso_tilt > self.MAX_TORSO_TILT:
                cue = "Keep chest up"
            elif knee_cave:
                cue = "Push knees out"

        return self.reps, cue, knee_ang, torso_tilt, hit_depth, knee_cave

# Landmark name -> index map
LANDMARK_IDX = {lm.name: lm.value for lm in mp_pose.PoseLandmark}
SQUAT = SquatCoach(LANDMARK_IDX, side="RIGHT")  # or "LEFT"


def extract_landmarks(result, frame_w, frame_h):
    """Return np.array shape (33, 4) of (x_px, y_px, z_rel, visibility)."""
    lm = result.pose_landmarks.landmark
    out = np.zeros((33, 4), dtype=np.float32)
    for i, p in enumerate(lm):
        x_px = p.x * frame_w
        y_px = p.y * frame_h
        z_rel = p.z  # negative is toward camera; unit ~ image width
        out[i] = (x_px, y_px, z_rel, p.visibility)
    return out

def main():
    cap = cv2.VideoCapture(CAM_INDEX)
    if FRAME_SIZE:
        cap.set(cv2.CAP_PROP_FRAME_WIDTH,  FRAME_SIZE[0])
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, FRAME_SIZE[1])

    csv_file = open("pose_log.csv", "w", newline="") if LOG_CSV else None
    csv_writer = None
    if csv_file:
        header = ["t"] + [f"{i}_{axis}" for i in range(33) for axis in ("x","y","z","v")]
        csv_writer = csv.writer(csv_file)
        csv_writer.writerow(header)

    fps_avg = 0.0
    last = time.time()

    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            frame = cv2.flip(frame, 1)
            h, w = frame.shape[:2]

            # Smaller processing frame for speed (optional)
            proc = cv2.resize(frame, (640, int(640*h/w))) if w > 640 else frame
            rgb = cv2.cvtColor(proc, cv2.COLOR_BGR2RGB)
            result = pose.process(rgb)

            if result.pose_landmarks:
                # Draw skeleton on the (possibly) smaller image
                mp_draw.draw_landmarks(
                    proc,
                    result.pose_landmarks,
                    mp_pose.POSE_CONNECTIONS,
                    landmark_drawing_spec=mp_styles.get_default_pose_landmarks_style()
                )

                # Landmarks in original frame coordinates
                # (Recompute using the original frame size for accurate overlay)
                rgb_full = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                res_full = pose.process(rgb_full)  # quick re-run on full frame
                if res_full.pose_landmarks:
                    lms = extract_landmarks(res_full, w, h)
                    reps, cue, knee_ang, torso_tilt, hit_depth, knee_cave = SQUAT.update(lms, w, h)

                    y0 = 40   # starting vertical position
                    dy = 40   # line spacing

                    cv2.putText(frame, f"Squats: {reps}", (10, y0),
                        cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 200, 255), 2)

                    cv2.putText(frame, f"Knee: {knee_ang:.0f}°", (10, y0 + dy),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 0), 2)

                    cv2.putText(frame, f"Torso: {torso_tilt:.0f}°", (10, y0 + 2*dy),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 0), 2)

                    cv2.putText(frame, cue, (10, y0 + 3*dy),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 150, 255), 2)




                    # Example angle at right knee
                    

                    # Optional: visualize Z by circle size or color
                    for i in range(33):
                        x, y, z, v = lms[i]
                        if v < 0.2:
                            continue
                        r = int(max(2, 6 - 4*z))  # nearer (more negative z) -> bigger
                        cv2.circle(frame, (int(x), int(y)), r, (255, 255, 255), -1)

                    # CSV logging
                    if csv_writer:
                        row = [time.time()]
                        for i in range(33):
                            row += list(lms[i])
                        csv_writer.writerow(row)

                # Paste the processed small preview (with pretty drawing) into top-right
                ph, pw = proc.shape[:2]
                frame[0:ph, w - pw:w] = proc

            # FPS
            now = time.time()
            inst = 1.0 / max(1e-6, now - last)
            last = now
            fps_avg = inst if fps_avg == 0 else 0.9*fps_avg + 0.1*inst
            # if SHOW_FPS:
            #     cv2.putText(frame, f"FPS: {fps_avg:.1f}", (10, 40),
            #                 cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 200, 255), 2)

            cv2.imshow("MediaPipe Pose 3D (BlazePose GHUM)", frame)
            if cv2.waitKey(1) & 0xFF == ord('q'):
                break
    finally:
        cap.release()
        cv2.destroyAllWindows()
        if csv_file:
            csv_file.close()

if __name__ == "__main__":
    main()
