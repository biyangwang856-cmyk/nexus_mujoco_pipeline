"""Nexus workcells, manipulation providers and episode collection."""
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

from nexus.core.registry import discover

discover()
