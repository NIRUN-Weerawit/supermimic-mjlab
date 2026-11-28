"""Real-time PICO (SMPL) -> G1 reference pipeline for SuperMimic policies.

Data flow, one control tick at 50 Hz::

  PICO pose stream (ZMQ "pose" topic or a recording)
    -> SmplFrame (pelvis-local SMPL rotations + world pelvis orientation)
    -> SmplToG1Retargeter      (damped least-squares IK on the G1 MJCF)
    -> FixedRateResampler      (irregular timestamps -> 50 Hz grid)
    -> ReferenceBuffer         (joint vel, heading alignment, goal window)
    -> actor goal (640)        (same layout as ``mdp.features.GoalFeatures``)
"""

from .goal import GoalWindowCfg, ReferenceBuffer, ReferenceFrame
from .retarget import RetargetCfg, SmplToG1Retargeter
from .smpl import SmplFrame, SmplSkeleton
from .stream import (
  FixedRateResampler,
  PoseMessageDecoder,
  RecordingSource,
  SampleInterpolator,
  ZmqPoseSubscriber,
)

__all__ = [
  "FixedRateResampler",
  "GoalWindowCfg",
  "PoseMessageDecoder",
  "RecordingSource",
  "ReferenceBuffer",
  "ReferenceFrame",
  "RetargetCfg",
  "SampleInterpolator",
  "SmplFrame",
  "SmplSkeleton",
  "SmplToG1Retargeter",
  "ZmqPoseSubscriber",
]
