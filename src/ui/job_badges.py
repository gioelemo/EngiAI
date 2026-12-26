"""The status badge each SLURM job shows in the chat's job monitor."""

from __future__ import annotations

from typing import Any, Literal, TypedDict

BadgeColor = Literal["blue", "orange", "gray", "red"]


class Badge(TypedDict):
    """``st.badge`` arguments."""

    label: str
    icon: str
    color: BadgeColor
    help: str


# SLURM state code -> the badge a running job shows.
_JOB_STATE_BADGES: dict[str, tuple[str, str, BadgeColor]] = {
    "R": ("Running", ":material/play_arrow:", "blue"),
    "RUNNING": ("Running", ":material/play_arrow:", "blue"),
    "PD": ("Pending", ":material/schedule:", "orange"),
    "PENDING": ("Pending", ":material/schedule:", "orange"),
    "CG": ("Completing", ":material/hourglass_bottom:", "blue"),
    "COMPLETING": ("Completing", ":material/hourglass_bottom:", "blue"),
    "CF": ("Configuring", ":material/settings:", "blue"),
    "CONFIGURING": ("Configuring", ":material/settings:", "blue"),
    "S": ("Suspended", ":material/pause:", "orange"),
    "SUSPENDED": ("Suspended", ":material/pause:", "orange"),
}


def job_state_badge(status: dict[str, Any]) -> Badge:
    """``st.badge`` arguments for a job's status from ``get_job_status_display``.

    The status comes from squeue, which lists only jobs still in the queue, so a
    job that left it is "Finished" in neutral gray: it may have succeeded or
    failed, and only its output says which. It used to show as a green
    "COMPLETED" either way.
    """
    if not status["success"]:
        return {
            "label": "Status unavailable",
            "icon": ":material/error:",
            "color": "red",
            "help": str(status.get("error", "Unknown error")),
        }
    if status["is_completed"]:
        return {
            "label": "Finished",
            "icon": ":material/flag:",
            "color": "gray",
            "help": "No longer in the queue. Check the job's output for its exit status.",
        }
    state = status["state"]
    # Annotated, or mypy 2.5 infers the fallback's colour as plain str.
    unknown: tuple[str, str, BadgeColor] = (state, ":material/info:", "gray")
    label, icon, color = _JOB_STATE_BADGES.get(state, unknown)
    return {
        "label": label,
        "icon": icon,
        "color": color,
        "help": f"SLURM state {state}",
    }
