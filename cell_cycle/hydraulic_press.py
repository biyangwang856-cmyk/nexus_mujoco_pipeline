"""Volume balance for the two-speed hand press in the cell station.

The pump state has only two scalars. Pressure is fed back into the next
inlet stroke to end rapid filling when the workpiece starts resisting.
All dimensions are SI. These parameters describe the simulation fixture.
"""

from dataclasses import dataclass
import math

PISTON_AREA = math.pi * (0.0156**2)
COMPLIANCE = 1.5e-13
RELIEF_PRESSURE = 5_000_000.0
STROKE_VOLUME = 0.95e-6  # m³ per radian at operating pressure
RETURN_COEFFICIENT = 2.2e-7


def _fraction(x: float) -> float:
    return min(1.0, max(0.0, x))


def _rapid_fill(x: float) -> float:
    t = _fraction(x)
    return 1.0 - t * t * (3.0 - 2.0 * t)


@dataclass
class Circuit:
    volume: float = 0.0
    pressure: float = 0.0

    def advance(self, dt: float, stroke: float, opening: float, extension: float):
        """Return ram force and opposing handle torque for the next solver step.

        The inlet check valve admits fluid on a positive stroke only. The
        additional seven parts of pump displacement taper to zero between
        36 and 41.5 mm of travel or between 17 and 157 kPa of back pressure.
        """
        travel = _rapid_fill((extension - 0.036) / (0.0415 - 0.036))
        load = _rapid_fill((self.pressure - 17_000.0) / 140_000.0)
        delivery = STROKE_VOLUME * (1.0 + 7.0 * (travel * load))
        charged = self.volume + delivery * max(0.0, stroke)
        swept = PISTON_AREA * max(0.0, extension)

        # Discharge through the return orifice, then the pressure relief valve.
        head = max(0.0, charged - swept) / COMPLIANCE
        fraction = _fraction((1.4 - opening) / 1.3)
        returned = min(charged, RETURN_COEFFICIENT * fraction * math.sqrt(head) * dt)
        available = charged - returned
        overflow = max(0.0, available - swept - RELIEF_PRESSURE * COMPLIANCE)
        self.volume = available - overflow
        self.pressure = max(0.0, self.volume - swept) / COMPLIANCE
        torque = -self.pressure * delivery if stroke > 0 else 0.0
        return PISTON_AREA * self.pressure, torque
