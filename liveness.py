import math
import secrets
import time


class LivenessChallenge:
    """Require a randomized head turn; this is not a certified anti-spoof model."""

    def __init__(self, center_samples=8, turn_frames=5, timeout_seconds=15,
                 verified_seconds=3, turn_threshold=0.18):
        self.center_samples = center_samples
        self.turn_frames = turn_frames
        self.timeout_seconds = timeout_seconds
        self.verified_seconds = verified_seconds
        self.turn_threshold = turn_threshold
        self.reset()

    def reset(self):
        self.state = "center"
        self.center_offsets = []
        self.baseline = None
        self.direction = None
        self.turn_count = 0
        self.started_at = None
        self.verified_until = None

    @staticmethod
    def _nose_offset(face):
        if len(face) < 10:
            return None

        right_eye_x, right_eye_y = float(face[4]), float(face[5])
        left_eye_x, left_eye_y = float(face[6]), float(face[7])
        nose_x, nose_y = float(face[8]), float(face[9])
        if not all(math.isfinite(value) for value in (
                right_eye_x, right_eye_y, left_eye_x, left_eye_y, nose_x, nose_y)):
            return None

        eye_distance = math.hypot(right_eye_x - left_eye_x, right_eye_y - left_eye_y)
        if eye_distance <= 1:
            return None

        return (nose_x - (right_eye_x + left_eye_x) / 2) / eye_distance

    def update(self, face, now=None):
        now = time.monotonic() if now is None else now
        offset = self._nose_offset(face)
        if offset is None:
            self.reset()
            return False, "Face landmarks unavailable"

        if self.state == "verified":
            if now < self.verified_until:
                return True, "Liveness verified"
            self.reset()

        if self.started_at is None:
            self.started_at = now
        elif now - self.started_at > self.timeout_seconds:
            self.reset()
            self.started_at = now
            return False, "Challenge timed out; hold still"

        if self.state == "center":
            self.center_offsets.append(offset)
            if len(self.center_offsets) < self.center_samples:
                return False, "Hold still to start liveness check"

            ordered = sorted(self.center_offsets)
            self.baseline = ordered[len(ordered) // 2]
            self.direction = secrets.choice(("left", "right"))
            self.state = "turn"
            return False, f"Turn your head toward screen {self.direction}"

        delta = offset - self.baseline
        turned = (delta <= -self.turn_threshold if self.direction == "left"
                  else delta >= self.turn_threshold)
        self.turn_count = self.turn_count + 1 if turned else 0

        if self.turn_count < self.turn_frames:
            return False, f"Turn your head toward screen {self.direction}"

        self.state = "verified"
        self.verified_until = now + self.verified_seconds
        return True, "Liveness verified"
