"""Curated poses for on-model photos.

Each pose declares its `view`: front poses keep the chest print fully visible and unobstructed (no
crossed arms, side profile or back view), back poses (for designs printed on the back, from a
back-view mockup) keep the back print fully visible, flat and unobstructed. The view picks the
framing of the instruction (chin-down crop from the front, nape-down crop from behind), whatever
the pose. Labels are shown in the UI; instructions go to the image editor.
"""

from dataclasses import dataclass

from lookpress.core.application.edit_from_photo import (
    ON_MODEL_DEFAULT_BACK_POSE,
    ON_MODEL_DEFAULT_POSE,
    OnModelView,
)


@dataclass(frozen=True)
class OnModelPose:
    id: str
    label: str
    instruction: str
    view: OnModelView = OnModelView.FRONT


DEFAULT_POSE = "front"

POSES: tuple[OnModelPose, ...] = (
    OnModelPose(DEFAULT_POSE, "Front, relaxed arms", ON_MODEL_DEFAULT_POSE),
    OnModelPose(
        "hands_in_pockets",
        "Hands in pockets",
        "Standing facing the camera with both hands casually in the front trouser pockets, arms "
        "relaxed along the sides, hands well below the hem of the garment",
    ),
    OnModelPose(
        "one_hand_in_pocket",
        "One hand in pocket",
        "Standing facing the camera with one hand casually in a front trouser pocket and the other "
        "arm relaxed at the side",
    ),
    OnModelPose(
        "three_quarter",
        "Three-quarter turn",
        "Body turned slightly, about 20 degrees, towards a three-quarter view, the chest still mostly "
        "facing the camera so the whole print stays readable, arms relaxed at the sides",
    ),
    OnModelPose(
        "walking",
        "Walking toward camera",
        "Walking towards the camera mid-stride, torso upright and facing the camera, a natural arm "
        "swing kept low beside the hips",
    ),
    OnModelPose(
        "adjusting_sleeve",
        "Adjusting sleeve",
        "Standing facing the camera, one hand lightly adjusting the opposite sleeve at the upper arm, "
        "reaching it from the outside so the forearm never crosses in front of the chest",
    ),
    OnModelPose("back", "Back, relaxed arms", ON_MODEL_DEFAULT_BACK_POSE, OnModelView.BACK),
    OnModelPose(
        "back_over_shoulder",
        "Back, looking over shoulder",
        "Standing with the back to the camera, head turned slightly over one shoulder, the torso and "
        "shoulders still squarely facing away so the back of the garment stays flat, arms relaxed at "
        "the sides",
        OnModelView.BACK,
    ),
)

_BY_ID = {pose.id: pose for pose in POSES}


def get_pose(pose_id: str) -> OnModelPose:
    try:
        return _BY_ID[pose_id]
    except KeyError:
        raise KeyError(f"unknown on-model pose: {pose_id}") from None
