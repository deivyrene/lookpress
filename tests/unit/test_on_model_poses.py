import pytest

from lookpress.core.application.edit_from_photo import (
    ON_MODEL_DEFAULT_BACK_POSE,
    ON_MODEL_DEFAULT_POSE,
    OnModelView,
)
from lookpress.web_media.on_model_poses import DEFAULT_POSE, POSES, get_pose


def test_the_front_pose_is_the_default_and_the_editor_default() -> None:
    assert POSES[0].id == DEFAULT_POSE == "front"
    assert get_pose(DEFAULT_POSE).instruction == ON_MODEL_DEFAULT_POSE


def test_the_catalog_offers_curated_poses_with_unique_ids_and_english_labels() -> None:
    ids = [p.id for p in POSES]

    assert len(ids) == len(set(ids)) >= 6
    assert {"hands_in_pockets", "one_hand_in_pocket", "three_quarter", "walking", "adjusting_sleeve"} <= set(
        ids
    )
    assert get_pose("hands_in_pockets").label == "Hands in pockets"
    assert all(p.label and p.instruction for p in POSES)


def test_no_front_pose_hides_the_chest_print() -> None:
    for pose in POSES:
        if pose.view is not OnModelView.FRONT:
            continue
        text = f"{pose.id} {pose.label} {pose.instruction}".lower()
        for banned in ("crossed", "cruzados", "side profile", "perfil", "back view", "espalda"):
            assert banned not in text, (pose.id, banned)


def test_poses_are_front_views_unless_declared_back() -> None:
    assert get_pose(DEFAULT_POSE).view is OnModelView.FRONT
    assert {p.id for p in POSES if p.view is OnModelView.BACK} == {"back", "back_over_shoulder"}


def test_back_poses_keep_the_back_print_visible() -> None:
    back = get_pose("back")
    over_shoulder = get_pose("back_over_shoulder")

    assert back.label == "Back, relaxed arms"
    assert back.instruction == ON_MODEL_DEFAULT_BACK_POSE
    assert over_shoulder.label == "Back, looking over shoulder"
    for pose in (back, over_shoulder):
        text = pose.instruction.lower()
        assert "back to the camera" in text
        for banned in ("crossed", "hands on the back", "facing the camera"):
            assert banned not in text, (pose.id, banned)
    assert "over one shoulder" in over_shoulder.instruction
    assert "squarely" in over_shoulder.instruction


def test_unknown_pose_raises() -> None:
    with pytest.raises(KeyError, match="pose"):
        get_pose("arms_crossed")
