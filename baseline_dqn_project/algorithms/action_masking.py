"""Utilities for masking visited-city actions."""
import numpy as np


def valid_action_mask(visited):
    return np.asarray(visited) == 0


def masked_argmax(q_values, mask):
    mask = np.asarray(mask, dtype=bool)
    if not mask.any():
        raise ValueError("No valid actions remain")
    return int(np.where(mask, q_values, -np.inf).argmax())
