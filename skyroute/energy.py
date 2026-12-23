"""Drone flight and energy model.

A deliberately simple, documented model (not flight-tested):

* Power draw follows the hover approximation used by Dorling et al. (2017), "Vehicle Routing
  Problems for Drone Delivery": P = c * (m_empty + m_payload) ** 1.5. Power therefore depends on
  the payload still on board, which makes the energy of a sortie depend on the visiting order.
* The drone holds a constant airspeed. With a steady wind w, the ground speed along a unit
  direction u is  w.u + sqrt(v_a^2 - (u x w)^2),  so a leg and its reverse take different times.
* Waiting and lowering a parcel are done hovering, at the same payload-dependent power.

Units: km, minutes, kg, W, Wh.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np


@dataclass(frozen=True)
class DroneSpec:
    airspeed: float = 1.0  # km/min (60 km/h)
    empty_mass: float = 2.0  # kg, frame + battery
    max_payload: float = 2.5  # kg
    battery_wh: float = 300.0
    reserve: float = 0.2  # fraction of the battery never planned for
    power_coef: float = 70.7  # W / kg^1.5, about 200 W with no payload
    service_min: float = 1.0  # hover time to lower one parcel
    swap_min: float = 5.0  # battery swap and reload at the depot

    @property
    def usable_wh(self) -> float:
        return self.battery_wh * (1 - self.reserve)

    def power_w(self, payload):
        return self.power_coef * (self.empty_mass + np.asarray(payload, float)) ** 1.5

    def energy_wh(self, payload, minutes):
        return self.power_w(payload) * np.asarray(minutes, float) / 60.0

    def to_dict(self) -> dict:
        return asdict(self)


def ground_speed(direction: np.ndarray, wind: np.ndarray, airspeed: float) -> np.ndarray:
    """Ground speed along unit direction vectors (..., 2) with a steady wind (2,)."""
    wind = np.asarray(wind, float)
    if np.linalg.norm(wind) >= airspeed:
        raise ValueError("wind speed must be below the airspeed")
    along = direction @ wind
    cross = direction[..., 0] * wind[1] - direction[..., 1] * wind[0]
    return along + np.sqrt(airspeed**2 - cross**2)
