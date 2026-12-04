"""Occlusion-aware 4D spatial memory state machine for dynamic scene objects."""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Literal

import numpy as np

TrackedState = Literal["VISIBLE", "OCCLUDED", "RE-ACQUIRED"]


@dataclass(frozen=True)
class ObjectObservation:
    """Single-frame visual observation of a tracked 3D object cluster."""

    obj_id: str
    position: tuple[float, float, float] | np.ndarray
    bbox_extents: tuple[float, float, float] | np.ndarray
    visibility: float
    velocity: tuple[float, float, float] | np.ndarray | None = None
    gt_position: tuple[float, float, float] | np.ndarray | None = None
    predicted_path: list[list[float]] | None = None


@dataclass(frozen=True)
class TrackedObjectSnapshot:
    """JSON-serializable per-frame spatial memory readout streamed to HUD and 3D viewer."""

    id: str
    state: TrackedState
    position: list[float]
    velocity: list[float]
    bbox_extents: list[float]
    visibility: float
    uncertainty_radius: float
    gt_position: list[float] | None = None
    localization_error_cm: float | None = None
    recovery_error_cm: float | None = None
    predicted_path: list[list[float]] = field(default_factory=list)

    def to_dict(self) -> dict[str, object]:
        out: dict[str, object] = {
            "id": self.id,
            "state": self.state,
            "position": [round(v, 4) for v in self.position],
            "velocity": [round(v, 4) for v in self.velocity],
            "bbox_extents": [round(v, 4) for v in self.bbox_extents],
            "visibility": round(self.visibility, 4),
            "uncertainty_radius": round(self.uncertainty_radius, 4),
            "predicted_path": [[round(x, 4) for x in pt] for pt in self.predicted_path],
        }
        if self.gt_position is not None:
            out["gt_position"] = [round(v, 4) for v in self.gt_position]
        if self.localization_error_cm is not None:
            out["localization_error_cm"] = round(self.localization_error_cm, 3)
        if self.recovery_error_cm is not None:
            out["recovery_error_cm"] = round(self.recovery_error_cm, 3)
        return out


@dataclass
class _TrackSlot:
    obj_id: str
    state: TrackedState
    pos: np.ndarray  # [3] float64
    vel: np.ndarray  # [3] float64
    bbox_extents: np.ndarray  # [3] float64
    visibility: float
    base_radius: float
    uncertainty_radius: float
    occlusion_duration_sec: float
    last_timestamp: float
    reacquire_hold_remaining: int = 0
    last_recovery_error_cm: float | None = None


class OcclusionMemoryTracker:
    """Maintains persistent 3D object state, kinematic propagation & uncertainty under occlusion.

    Transitions:
      - visibility < occlusion_enter_thresh (0.25) -> OCCLUDED
        Freezes raw visual updates, propagates 3D pose with constant-velocity kinematics,
        and inflates uncertainty_radius linearly with occlusion duration.
      - visibility >= reacquire_exit_thresh (0.35) inside uncertainty gate -> RE-ACQUIRED
        Computes recovery localization error (cm) between predicted and re-emerging pose,
        resumes visual tracking, and decays uncertainty back to nominal object radius.
    """

    def __init__(
        self,
        occlusion_enter_thresh: float = 0.25,
        reacquire_exit_thresh: float = 0.35,
        uncertainty_growth_rate: float = 0.32,
        min_gate_slack: float = 0.28,
        velocity_ema: float = 0.65,
        reacquire_pulse_frames: int = 3,
        path_horizon_sec: float = 1.2,
        path_steps: int = 12,
    ) -> None:
        self.occlusion_enter_thresh = occlusion_enter_thresh
        self.reacquire_exit_thresh = reacquire_exit_thresh
        self.uncertainty_growth_rate = uncertainty_growth_rate
        self.min_gate_slack = min_gate_slack
        self.velocity_ema = velocity_ema
        self.reacquire_pulse_frames = reacquire_pulse_frames
        self.path_horizon_sec = path_horizon_sec
        self.path_steps = path_steps
        self._slots: dict[str, _TrackSlot] = {}

    def reset(self) -> None:
        self._slots.clear()

    def predict_path(
        self,
        pos: np.ndarray,
        vel: np.ndarray,
        horizon_sec: float | None = None,
        steps: int | None = None,
    ) -> list[list[float]]:
        """Generate smooth constant-velocity 3D trajectory rollout for overlay rendering."""
        h = self.path_horizon_sec if horizon_sec is None else horizon_sec
        n_steps = self.path_steps if steps is None else steps
        pts: list[list[float]] = []
        for s_i in range(1, n_steps + 1):
            dt = (s_i / max(1, n_steps)) * h
            p_next = pos + vel * dt
            pts.append([float(p_next[0]), float(p_next[1]), float(p_next[2])])
        return pts

    def update(
        self,
        timestamp_sec: float,
        observations: list[ObjectObservation],
    ) -> list[TrackedObjectSnapshot]:
        """Advance persistent spatial memory by one timestamp and return tracked snapshots."""
        snapshots: list[TrackedObjectSnapshot] = []

        for obs in observations:
            meas_pos = np.asarray(obs.position, dtype=np.float64)
            extents = np.asarray(obs.bbox_extents, dtype=np.float64)
            vis = float(min(1.0, max(0.0, obs.visibility)))
            base_r = max(0.05, 0.5 * float(np.linalg.norm(extents)) * 0.72)
            gt_arr = np.asarray(obs.gt_position, dtype=np.float64) if obs.gt_position is not None else None

            slot = self._slots.get(obs.obj_id)
            if slot is None:
                init_vel = (
                    np.asarray(obs.velocity, dtype=np.float64)
                    if obs.velocity is not None
                    else np.zeros(3, dtype=np.float64)
                )
                init_state: TrackedState = (
                    "VISIBLE" if vis >= self.occlusion_enter_thresh else "OCCLUDED"
                )
                slot = _TrackSlot(
                    obj_id=obs.obj_id,
                    state=init_state,
                    pos=meas_pos.copy(),
                    vel=init_vel.copy(),
                    bbox_extents=extents.copy(),
                    visibility=vis,
                    base_radius=base_r,
                    uncertainty_radius=base_r,
                    occlusion_duration_sec=0.0,
                    last_timestamp=timestamp_sec,
                )
                self._slots[obs.obj_id] = slot
                rec_err = None
            else:
                dt = max(1e-4, timestamp_sec - slot.last_timestamp)
                slot.last_timestamp = timestamp_sec
                slot.visibility = vis
                rec_err = None

                if slot.state == "OCCLUDED":
                    # Propagate frozen velocity estimate forward before testing re-emergence
                    pred_pos = slot.pos + slot.vel * dt
                    new_dur = slot.occlusion_duration_sec + dt
                    new_uncert = slot.base_radius + self.uncertainty_growth_rate * new_dur
                    gate_radius = max(new_uncert * 2.0, slot.base_radius + self.min_gate_slack)
                    innov_dist = float(np.linalg.norm(meas_pos - pred_pos))

                    if vis >= self.reacquire_exit_thresh and innov_dist <= gate_radius:
                        slot.state = "RE-ACQUIRED"
                        rec_err = innov_dist * 100.0
                        slot.last_recovery_error_cm = rec_err
                        if obs.velocity is not None:
                            slot.vel = np.asarray(obs.velocity, dtype=np.float64)
                        else:
                            # Blend pre-occlusion velocity with post-emergence step delta
                            inst_v = (meas_pos - slot.pos) / dt
                            slot.vel = 0.5 * slot.vel + 0.5 * inst_v
                        slot.pos = meas_pos.copy()
                        slot.bbox_extents = extents.copy()
                        slot.base_radius = base_r
                        slot.uncertainty_radius = base_r
                        slot.occlusion_duration_sec = 0.0
                        slot.reacquire_hold_remaining = max(0, self.reacquire_pulse_frames - 1)
                    else:
                        # Remain OCCLUDED: freeze visual measurement, propagate pose & grow uncertainty
                        slot.state = "OCCLUDED"
                        slot.pos = pred_pos
                        slot.occlusion_duration_sec = new_dur
                        slot.uncertainty_radius = new_uncert
                else:
                    if vis < self.occlusion_enter_thresh:
                        # Enter OCCLUDED: freeze visual update and propagate from last known velocity
                        slot.state = "OCCLUDED"
                        slot.occlusion_duration_sec = dt
                        slot.pos = slot.pos + slot.vel * dt
                        slot.uncertainty_radius = slot.base_radius + self.uncertainty_growth_rate * dt
                        slot.reacquire_hold_remaining = 0
                    else:
                        if slot.state == "RE-ACQUIRED" and slot.reacquire_hold_remaining > 0:
                            slot.reacquire_hold_remaining -= 1
                        else:
                            slot.state = "VISIBLE"

                        if obs.velocity is not None:
                            meas_vel = np.asarray(obs.velocity, dtype=np.float64)
                            a = self.velocity_ema
                            slot.vel = (1.0 - a) * slot.vel + a * meas_vel
                        elif vis >= 0.70 or float(np.linalg.norm(slot.vel)) < 1e-4:
                            # Skip velocity EMA during grazing partial occlusion (< 0.70) to avoid edge-clipping bias
                            meas_vel = (meas_pos - slot.pos) / dt
                            a = self.velocity_ema
                            slot.vel = (1.0 - a) * slot.vel + a * meas_vel
                        slot.pos = meas_pos.copy()
                        slot.bbox_extents = extents.copy()
                        slot.base_radius = base_r
                        slot.uncertainty_radius = base_r
                        slot.occlusion_duration_sec = 0.0

            loc_err_cm: float | None = None
            if gt_arr is not None:
                loc_err_cm = float(np.linalg.norm(slot.pos - gt_arr)) * 100.0

            path = obs.predicted_path if obs.predicted_path is not None else self.predict_path(slot.pos, slot.vel)
            snapshots.append(
                TrackedObjectSnapshot(
                    id=slot.obj_id,
                    state=slot.state,
                    position=slot.pos.tolist(),
                    velocity=slot.vel.tolist(),
                    bbox_extents=slot.bbox_extents.tolist(),
                    visibility=slot.visibility,
                    uncertainty_radius=slot.uncertainty_radius,
                    gt_position=gt_arr.tolist() if gt_arr is not None else None,
                    localization_error_cm=loc_err_cm,
                    recovery_error_cm=rec_err if rec_err is not None else (
                        slot.last_recovery_error_cm if slot.state == "RE-ACQUIRED" else None
                    ),
                    predicted_path=path,
                )
            )

        return snapshots
