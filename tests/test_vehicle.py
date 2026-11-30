import math
import pytest
from mobility_control.vehicle import LongitudinalVehicle, VehicleParameters


def make_vehicle():
    v = LongitudinalVehicle(VehicleParameters(), dt_s=0.1)
    v.reset(15.0)
    return v


def test_force_balance_includes_all_road_loads():
    v = make_vehicle()
    loads = v.road_loads(20.0, 5.0)
    assert loads["aero_force_n"] > 0
    assert loads["rolling_force_n"] > 0
    assert loads["grade_force_n"] > 0
    assert v.road_loads(20.0, -5.0)["grade_force_n"] < 0


def test_drag_scales_quadratically_with_speed():
    v = make_vehicle()
    f1 = v.road_loads(10.0, 0.0)["aero_force_n"]
    f2 = v.road_loads(20.0, 0.0)["aero_force_n"]
    assert f2 == pytest.approx(4.0 * f1)


def test_throttle_increases_speed_and_brake_decreases_speed():
    v = make_vehicle()
    initial = v.speed_mps
    for _ in range(10):
        driven = v.step(1.0, 0.0)
    assert driven["speed_mps"] > initial
    before_brake = v.speed_mps
    for _ in range(10):
        braked = v.step(-1.0, 0.0)
    assert braked["speed_mps"] < before_brake


def test_speed_is_bounded_and_energy_nonnegative():
    v = make_vehicle()
    for _ in range(500):
        out = v.step(1.0, 0.0)
    assert 0 <= out["speed_mps"] <= v.params.max_speed_mps
    assert out["propulsion_energy_j"] >= 0
    assert out["dissipated_brake_energy_j"] >= 0


def test_invalid_vehicle_parameters_are_rejected():
    with pytest.raises(ValueError):
        LongitudinalVehicle(VehicleParameters(mass_kg=-1), .1)
