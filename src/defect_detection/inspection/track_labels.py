from __future__ import annotations

from collections import defaultdict

from defect_detection.inspection.types import Detection

UNKNOWN = "unknown"


class TrackLabelStabilizer:
    def __init__(
        self,
        commit_score: float = 3.0,
        min_frames: int = 2,
        zone_frac: float = 0.15,
    ):
        self.commit_score = commit_score
        self.min_frames = min_frames
        self.zone_frac = zone_frac
        self.votes: dict[int, dict[str, float]] = defaultdict(lambda: defaultdict(float))
        self.frames_seen: dict[int, int] = defaultdict(int)
        self.committed: dict[int, str] = {}

    def update(self, detections: list[Detection], frame_width: int) -> None:
        mid_x = frame_width // 2
        zone_half = self.zone_frac * frame_width
        for det in detections:
            track_id = det.get("track_id")
            cls = det.get("defect_type")
            if track_id is None or cls is None or cls == UNKNOWN:
                continue
            if track_id in self.committed:
                continue
            x, _y, w, _h = det["bbox"]
            cx = x + w // 2
            if abs(cx - mid_x) > zone_half:
                continue
            conf = float(det.get("confidence", 0.0))
            self.votes[track_id][cls] += conf
            self.frames_seen[track_id] += 1
            scores = self.votes[track_id]
            if self.frames_seen[track_id] >= self.min_frames and scores:
                top = max(scores, key=scores.get)
                if scores[top] >= self.commit_score:
                    self.committed[track_id] = top

    def label_for(self, track_id: int) -> str | None:
        if track_id in self.committed:
            return self.committed[track_id]
        v = self.votes.get(track_id)
        if not v:
            return None
        return max(v, key=v.get)

    def is_committed(self, track_id: int) -> bool:
        return track_id in self.committed

    def reset(self) -> None:
        self.votes.clear()
        self.frames_seen.clear()
        self.committed.clear()
