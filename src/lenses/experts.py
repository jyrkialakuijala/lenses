"""Who reviews: experts built from a taxonomy, or read from a generated panel.

An expert has `values`, the coordinates the review learns over and balances
(for example its concern and its stance), a `viewpoint` text that goes into
the prompt, a system prompt, and optionally reminders dealt from the library.
"""

from dataclasses import dataclass

from .requests import PANEL_SYSTEM, REVIEW_SYSTEM

PANEL_AXES = (("concern", "concerns"), ("stance", "stances"), ("background", "backgrounds"),
              ("method", "methods"))


@dataclass(frozen=True)
class Expert:
    id: str
    values: tuple  # ((axis, value), ...)
    viewpoint: str
    system: str
    reminders: str = ""  # see toolkit.py; a block of its own in the prompt


def taxonomy_experts(taxonomy: dict) -> list:
    """One expert per concern x stance of a taxonomy file."""
    experts = []
    for concern in taxonomy["concerns"]:
        for stance in taxonomy["stances"]:
            experts.append(Expert(
                "%s.%s" % (concern["id"], stance["id"]),
                (("concern", concern["id"]), ("stance", stance["id"])),
                "Concern: %s. %s\nStance: %s. %s" % (
                    concern["name"], concern["text"], stance["name"], stance["text"]),
                REVIEW_SYSTEM))
    return experts


def panel_experts(panel: dict) -> list:
    """The numbered experts of a panel written by `lenses -num`."""
    experts = []
    for entry in panel["experts"]:
        if entry.get("pinned"):
            values = (("pinned", str(entry["number"])),)
        else:
            values = tuple((axis, entry[key]) for axis, key in PANEL_AXES)
        experts.append(Expert("e%05d" % entry["number"], values,
                              "%s\n%s" % (entry["title"], entry["bio"]), PANEL_SYSTEM))
    return experts
