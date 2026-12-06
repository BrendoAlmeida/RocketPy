"""Regression tests for the RocketPy flight performance paths."""

import json
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest
from rocketpy import Flight, Function, Rocket
from rocketpy._encoders import RocketPyDecoder, RocketPyEncoder
from rocketpy.mathutils.vector_matrix import Matrix, Vector
from scipy.integrate import LSODA, RK45


def make_event_step(start, stop, controllers=(), parachutes=(), sensors=()):
    flight = object.__new__(Flight)
    flight.t = stop
    flight.solution = [[start], [stop]]
    flight.parachutes = list(parachutes)
    flight._controllers = list(controllers)
    flight.rocket = SimpleNamespace(sensors=list(sensors))
    flight.sensors = []
    flight.env = object()
    phase = SimpleNamespace(
        t=start,
        clear=False,
        solver=SimpleNamespace(dense_output=Mock()),
        derivative=Mock(),
    )
    return flight, phase


def check_event_nodes(flight, phase):
    return flight._Flight__process_overshootable_nodes(phase, 0, 0)


class DiscreteController:
    is_continuous = False
    sampling_rate = 4

    def __init__(self, record):
        self.record = record

    def __call__(self, t, state, *_):
        self.record.append(("controller", t, state.copy()))


@pytest.mark.parametrize("only_sample_at_end", [False, True])
def test_overshoot_skips_dense_output_if_iterator_has_no_nodes(only_sample_at_end):
    controller = DiscreteController([])
    controllers = [controller] if only_sample_at_end else []
    flight, phase = make_event_step(0.2, 0.25, controllers=controllers)

    assert check_event_nodes(flight, phase) is False
    phase.solver.dense_output.assert_not_called()
    assert controller.record == []


def test_overshoot_one_node_uses_scalar_dense_output():
    controller = DiscreteController([])
    flight, phase = make_event_step(0.2, 0.3, controllers=[controller])
    dense = Mock(return_value=np.array([1.0, 2.0]))
    phase.solver.dense_output.return_value = dense

    assert check_event_nodes(flight, phase) is False
    dense.assert_called_once_with(0.25)
    assert [(kind, t) for kind, t, _ in controller.record] == [("controller", 0.25)]
    np.testing.assert_array_equal(controller.record[0][2], [1.0, 2.0])


@pytest.mark.parametrize("solver_class", [RK45, LSODA])
@pytest.mark.parametrize("deploys", [False, True])
def test_batched_overshoot_preserves_states_callback_order_and_stop(
    monkeypatch, solver_class, deploys
):
    record = []
    controller = DiscreteController(record)
    chute = SimpleNamespace(sampling_rate=4)
    sensor = SimpleNamespace(component=SimpleNamespace(sampling_rate=4))
    flight, phase = make_event_step(0.2, 0.75, [controller], [chute], [sensor])

    def derivative(_t, _state):
        return np.array([1.0, -2.0])

    solver = solver_class(derivative, 0.2, [2.0, 4.0], 0.75, first_step=0.55)
    solver.step()
    dense = solver.dense_output()
    interpolate = Mock(wraps=dense)
    phase.solver.dense_output.return_value = interpolate
    phase.derivative = derivative

    def trigger(node, *_):
        assert node.parachutes == [chute]
        record.append(("trigger", node.t, node.y_sol.copy()))
        return deploys and node.t == 0.5

    def measure(components, state_derivative, t, state):
        assert components == [sensor]
        np.testing.assert_array_equal(state_derivative, [1.0, -2.0])
        record.append(("sensor", t, state.copy()))

    monkeypatch.setattr(
        flight, "_Flight__check_overshootable_parachute_triggers", trigger
    )
    monkeypatch.setattr(flight, "_Flight__measure_sensors", measure)

    assert check_event_nodes(flight, phase) is deploys
    interpolate.assert_called_once_with([0.25, 0.5])
    expected = [("trigger", 0.25), ("controller", 0.25), ("sensor", 0.25)]
    expected += [("trigger", 0.5)]
    if not deploys:
        expected += [("controller", 0.5), ("sensor", 0.5)]
    assert [(kind, t) for kind, t, _ in record] == expected
    for _, t, state in record:
        np.testing.assert_allclose(state, dense(t), rtol=1e-14, atol=1e-14)


def make_rocket(power_on_drag, power_off_drag=0.35):
    return Rocket(
        radius=0.05,
        mass=10,
        inertia=(1.0, 1.0, 0.02),
        power_off_drag=power_off_drag,
        power_on_drag=power_on_drag,
        center_of_mass_without_motor=0,
    )


@pytest.mark.parametrize(
    "kind",
    ["scalar", "callable", "function", "list", "headerless_csv", "mach_csv"],
)
def test_mach_drag_matches_public_function_without_viscosity(kind, tmp_path):
    points = [(0.0, 0.3), (0.9, 0.4), (1.2, 0.8), (2.0, 0.52)]
    if kind == "scalar":
        source = 0.4
    elif kind == "callable":

        def source(mach):
            return 0.4 + 0.02 * mach
    elif kind == "function":
        source = Function(points, interpolation="spline", extrapolation="natural")
    elif kind == "list":
        source = points
    else:
        path = tmp_path / "drag.csv"
        header = "mach,cd\n" if kind == "mach_csv" else ""
        path.write_text(header + "".join(f"{mach},{cd}\n" for mach, cd in points))
        source = str(path)
    flight = object.__new__(Flight)
    flight.rocket = make_rocket(source)
    drag = flight.rocket.power_on_drag_7d
    evaluate = flight._Flight__drag_coefficient

    for mach in (-0.2, 0.0, 0.9, 1.0, 1.2, 2.5):
        expected = drag(0.2, 0.3, mach, 300_000, 0.5, 0.6, 0.7)
        # The absent environment and rotation expose any accidental 7D math.
        assert (
            evaluate(drag, None, None, 120, mach, 1.2, 200, (0.5, 0.6, 0.7)) == expected
        )


def test_flight_drag_follows_replaced_source_and_multiaxis_csv(tmp_path):
    csv = tmp_path / "drag.csv"
    csv.write_text("mach,alpha,cd\n0,0,0.4\n0,1,0.6\n1,0,0.8\n1,1,1.0\n")

    def seven_dimensions(alpha, beta, mach, reynolds, pitch_rate, yaw_rate, roll_rate):
        return (
            alpha
            + 2 * beta
            + mach
            + 1e-5 * reynolds
            + pitch_rate
            + yaw_rate
            + roll_rate
        )

    flight = object.__new__(Flight)
    flight.rocket = make_rocket(0.45, str(csv))
    flight.rocket.power_on_drag_7d.set_source(seven_dimensions)
    viscosity = Mock(return_value=1e-5)
    flight.env = SimpleNamespace(
        dynamic_viscosity=SimpleNamespace(get_value_opt=viscosity)
    )
    velocity = Vector([-2.0, -1.0, -4.0])
    rotation = Matrix.identity()
    speed = abs(velocity)
    mach = 0.75
    density = 1.2
    rates = (0.4, 0.5, 0.6)
    alpha = np.arctan2(1.0, 4.0)
    beta = np.arctan2(2.0, 4.0)
    reynolds = density * speed * (2 * flight.rocket.radius) / 1e-5

    for drag in (flight.rocket.power_on_drag_7d, flight.rocket.power_off_drag_7d):
        expected = drag(alpha, beta, mach, reynolds, *rates)
        actual = flight._Flight__drag_coefficient(
            drag, rotation, velocity, speed, mach, density, 200, rates
        )
        assert actual == expected
    assert viscosity.call_count == 2


def test_drag_preserves_values_after_rocket_round_trip():
    rocket = make_rocket(
        Function([(0.0, 0.4), (1.0, 0.8), (2.0, 0.5)]),
        0.35,
    )
    restored = json.loads(json.dumps(rocket, cls=RocketPyEncoder), cls=RocketPyDecoder)
    flight = object.__new__(Flight)
    flight.rocket = restored
    flight.env = SimpleNamespace(dynamic_viscosity=Function([[0, 1e-5], [500, 1e-5]]))
    velocity = Vector([-1.0, -2.0, -4.0])
    for name in ("power_on_drag_7d", "power_off_drag_7d"):
        original = getattr(rocket, name)
        drag = getattr(restored, name)
        for mach in (0.0, 0.5, 1.0, 2.5):
            actual = flight._Flight__drag_coefficient(
                drag,
                Matrix.identity(),
                velocity,
                abs(velocity),
                mach,
                1.2,
                200,
                (0, 0, 0),
            )
            assert actual == original(0, 0, mach, 0, 0, 0, 0)


@pytest.mark.parametrize("shape", ["trapezoidal", "freeform"])
@pytest.mark.parametrize("with_airfoil", [False, True])
def test_fin_lift_matches_factorized_formula_across_mach(shape, with_airfoil):
    rocket = make_rocket(0.4)
    airfoil = (
        ([(x, 0.08 * x) for x in (-10, -1, 0, 1, 10)], "degrees")
        if with_airfoil
        else None
    )
    kwargs = {"n": 4, "position": -0.4, "cant_angle": 3.0, "airfoil": airfoil}
    if shape == "trapezoidal":
        fin = rocket.add_trapezoidal_fins(
            span=0.1, root_chord=0.12, tip_chord=0.05, **kwargs
        )
    else:
        fin = rocket.add_free_form_fins(
            shape_points=[(0, 0), (0.03, 0.10), (0.08, 0.10), (0.12, 0)], **kwargs
        )

    incompressible = 2 * np.pi
    if with_airfoil:
        incompressible = fin.airfoil_cl.differentiate(x=1e-3, dx=1e-3) * (180 / np.pi)
    mach = np.array([0.0, 0.1, 0.79, 0.8, 0.99, 1.0, 1.09, 1.1, 2.0, 3.0])
    clalpha = np.array([incompressible / fin._beta(value) for value in mach])
    cosine = np.cos(fin.gamma_c)
    planform = (2 * np.pi * fin.AR) / (clalpha * cosine)
    expected = (clalpha * planform * (fin.Af / fin.reference_area) * cosine) / (
        2 + planform * np.sqrt(1 + (2 / planform) ** 2)
    )
    np.testing.assert_allclose(fin.clalpha_single_fin(mach), expected, rtol=1e-14)
