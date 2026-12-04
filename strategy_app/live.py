"""Decisions for the live loop, kept apart from the screen so they can be tested."""
from __future__ import annotations


def on_new_bar(desired, last_target, last_bar, target: int, wanted, changed: bool):
    """The position to aim for after a new closed bar (+1 / 0 / -1, or None = no signal yet).

    wanted: the strategy's position after each bar, worked out with the settings in force now.
    changed: the settings are different from the ones used on the last bar."""
    if not changed:
        return target if target != last_target else desired
    before = wanted.get(last_bar, wanted.iloc[-2])        # what the NEW settings wanted on the last bar we acted on
    if target != before:
        return target                                     # a real signal under the new settings
    if desired in (1, -1) and target != desired:
        return 0                                          # the new settings would not hold this trade: close it
    return desired                                        # an edit alone never opens a trade
