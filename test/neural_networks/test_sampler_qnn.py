# This code is part of a Qiskit project.
#
# (C) Copyright IBM 2022, 2026.
# (C) Copyright UKRI-STFC (Hartree Centre) 2024, 2026.
#
# This code is licensed under the Apache License, Version 2.0. You may
# obtain a copy of this license in the LICENSE.txt file in the root directory
# of this source tree or at http://www.apache.org/licenses/LICENSE-2.0.
#
# Any modifications or derivative works of this code must retain this
# copyright notice, and modified files need to carry a notice indicating
# that they have been altered from the originals.

"""Test Sampler QNN with Terra primitives."""

from __future__ import annotations

import itertools
import unittest
from test import QiskitMachineLearningTestCase

import numpy as np
from ddt import ddt, idata
from qiskit.circuit import ClassicalRegister, Parameter, QuantumCircuit
from qiskit.circuit.library import real_amplitudes, zz_feature_map

from qiskit.primitives import StatevectorSampler
from qiskit.providers.fake_provider import GenericBackendV2
from qiskit.transpiler import CouplingMap
from qiskit.transpiler.preset_passmanagers import generate_preset_pass_manager

from qiskit_ibm_runtime import SamplerV2, Session
from qiskit_ibm_runtime.options import SamplerOptions, SimulatorOptions
from qiskit_machine_learning.primitives import QMLSampler as Sampler
import qiskit_machine_learning.optionals as _optionals
from qiskit_machine_learning.circuit.library import qnn_circuit
from qiskit_machine_learning.exceptions import QiskitMachineLearningError
from qiskit_machine_learning.gradients.param_shift.param_shift_sampler_gradient import (
    ParamShiftSamplerGradient,
)
from qiskit_machine_learning.neural_networks.sampler_qnn import SamplerQNN
from qiskit_machine_learning.utils import algorithm_globals

if _optionals.HAS_SPARSE:
    # pylint: disable=import-error
    from sparse import SparseArray
else:

    class SparseArray:  # type: ignore
        """Empty SparseArray class
        Replacement if sparse.SparseArray is not present.
        """

        pass


DEFAULT = "default"
SHOTS = "shots"
V2 = "v2"
SPARSE = [True, False]
SAMPLERS = [DEFAULT, SHOTS, V2]
INTERPRET_TYPES = [0, 1, 2]
BATCH_SIZES = [2]
INPUT_GRADS = [True, False]


@ddt
class TestSamplerQNN(QiskitMachineLearningTestCase):
    """Sampler QNN Tests."""

    def setUp(self):
        super().setUp()
        algorithm_globals.random_seed = 12345

        # define feature map and ansatz
        num_qubits = 2
        feature_map = zz_feature_map(num_qubits, reps=1)
        var_form = real_amplitudes(num_qubits, reps=1)

        # construct circuit
        self.qc = QuantumCircuit(num_qubits)
        self.qc.append(feature_map, range(2))
        self.qc.append(var_form, range(2))
        self.qc.measure_all()

        # store params
        self.input_params = list(feature_map.parameters)
        self.weight_params = list(var_form.parameters)

        # define interpret functions
        def interpret_1d(x):
            return sum((s == "1" for s in f"{x:0b}")) % 2

        self.interpret_1d = interpret_1d
        self.output_shape_1d = 2  # takes values in {0, 1}

        def interpret_2d(x):
            return np.array([self.interpret_1d(x), 2 * self.interpret_1d(x)])

        self.interpret_2d = interpret_2d
        self.output_shape_2d = (
            2,
            3,
        )  # 1st dim. takes values in {0, 1} 2nd dim in {0, 1, 2}

        # define sampler primitives
        self.sampler = Sampler()
        self.sampler_shots = Sampler(default_shots=100, seed=42)
        self.backend = GenericBackendV2(num_qubits=8, seed=123, noise_info=False)
        self.session = Session(backend=self.backend)
        simopts = SimulatorOptions(seed_simulator=123)
        self.sampler_opts = SamplerOptions(simulator=simopts)
        self.sampler_v2 = SamplerV2(mode=self.session, options=self.sampler_opts)
        self.pass_manager = None
        self.array_type = {True: SparseArray, False: np.ndarray}

    # pylint: disable=too-many-positional-arguments
    def _get_qnn(
        self, sparse, sampler_type, interpret_id, input_params, weight_params, input_grads
    ):
        """Construct QNN from configuration."""
        # get interpret setting
        interpret = None
        output_shape = None
        if interpret_id == 1:
            interpret = self.interpret_1d
            output_shape = self.output_shape_1d
        elif interpret_id == 2:
            interpret = self.interpret_2d
            output_shape = self.output_shape_2d

        # get quantum instance
        gradient = None
        if sampler_type == SHOTS:
            sampler = self.sampler_shots
        elif sampler_type == DEFAULT:
            sampler = self.sampler
        elif sampler_type == V2:
            sampler = self.sampler_v2

            if self.qc.layout is None:
                self.pass_manager = generate_preset_pass_manager(
                    optimization_level=1, backend=self.backend
                )
                self.qc = self.pass_manager.run(self.qc)
            gradient = ParamShiftSamplerGradient(
                sampler=self.sampler,
                pass_manager=self.pass_manager,
            )
        else:
            sampler = None

        # get interpret setting
        interpret = None
        output_shape = None
        if interpret_id == 1:
            interpret = self.interpret_1d
            output_shape = self.output_shape_1d
        elif interpret_id == 2:
            interpret = self.interpret_2d
            output_shape = self.output_shape_2d

        # construct QNN
        qnn = SamplerQNN(
            sampler=sampler,
            circuit=self.qc,
            input_params=input_params,
            weight_params=weight_params,
            sparse=sparse,
            interpret=interpret,
            output_shape=output_shape,
            gradient=gradient,
            input_gradients=input_grads,
        )
        return qnn

    def _verify_qnn(
        self,
        qnn: SamplerQNN,
        batch_size: int,
        input_data: np.ndarray | None,
        weights: np.ndarray | None,
    ) -> None:
        """
        Verifies that a QNN functions correctly
        """
        # evaluate QNN forward pass
        result = qnn.forward(input_data, weights)

        if input_data is None:
            batch_size = 1

        self.assertTrue(isinstance(result, self.array_type[qnn.sparse]))
        # check forward result shape
        self.assertEqual(result.shape, (batch_size, *qnn.output_shape))

        # evaluate QNN backward pass
        input_grad, weights_grad = qnn.backward(input_data, weights)

        if qnn.input_gradients:
            if input_data is not None:
                self.assertEqual(input_grad.shape, (batch_size, *qnn.output_shape, qnn.num_inputs))
                self.assertTrue(isinstance(input_grad, self.array_type[qnn.sparse]))
            else:
                # verify that input gradients are None if turned off
                self.assertIsNone(input_grad)
            if weights is not None:
                self.assertEqual(
                    weights_grad.shape, (batch_size, *qnn.output_shape, qnn.num_weights)
                )
                self.assertTrue(isinstance(weights_grad, self.array_type[qnn.sparse]))
            else:
                # verify that weight gradients are None if no weights
                self.assertIsNone(weights_grad)

        else:
            # verify that input gradients are None if turned off
            self.assertIsNone(input_grad)
            if weights is not None:
                self.assertEqual(
                    weights_grad.shape, (batch_size, *qnn.output_shape, qnn.num_weights)
                )
                self.assertTrue(isinstance(weights_grad, self.array_type[qnn.sparse]))
            else:
                # verify that weight gradients are None if no weights
                self.assertIsNone(weights_grad)

    @unittest.skipIf(not _optionals.HAS_SPARSE, "Sparse not available.")
    @idata(itertools.product(SPARSE, SAMPLERS, INTERPRET_TYPES, BATCH_SIZES, INPUT_GRADS))
    def test_sampler_qnn(self, config):
        """Sampler QNN Test."""

        sparse, sampler_type, interpret_type, batch_size, input_grads = config
        # Test QNN with input and weight params

        qnn = self._get_qnn(
            sparse,
            sampler_type,
            interpret_type,
            input_params=self.input_params,
            weight_params=self.weight_params,
            input_grads=True,
        )
        input_data = np.zeros((batch_size, qnn.num_inputs))
        weights = np.zeros(qnn.num_weights)
        self._verify_qnn(qnn, batch_size, input_data, weights)

        # Test QNN with no input params
        qnn = self._get_qnn(
            sparse,
            sampler_type,
            interpret_type,
            input_params=None,
            weight_params=self.weight_params + self.input_params,
            input_grads=input_grads,
        )
        input_data = None
        weights = np.zeros(qnn.num_weights)
        self._verify_qnn(qnn, batch_size, input_data, weights)

        # Test QNN with no weight params
        qnn = self._get_qnn(
            sparse,
            sampler_type,
            interpret_type,
            input_params=self.weight_params + self.input_params,
            weight_params=None,
            input_grads=input_grads,
        )
        input_data = np.zeros((batch_size, qnn.num_inputs))
        weights = None
        self._verify_qnn(qnn, batch_size, input_data, weights)

    @unittest.skipIf(not _optionals.HAS_SPARSE, "Sparse not available.")
    @idata(itertools.product(SPARSE, INTERPRET_TYPES, BATCH_SIZES))
    def test_sampler_qnn_gradient(self, config):
        """Sampler QNN Gradient Test."""

        # get configuration
        sparse, interpret_id, batch_size = config

        # get QNN
        qnn = self._get_qnn(
            sparse,
            DEFAULT,
            interpret_id,
            input_params=self.input_params,
            weight_params=self.weight_params,
            input_grads=True,
        )

        input_data = np.ones((batch_size, qnn.num_inputs))
        weights = np.ones(qnn.num_weights)
        input_grad, weights_grad = qnn.backward(input_data, weights)

        # test input gradients
        eps = 1e-2
        for k in range(qnn.num_inputs):
            delta = np.zeros(input_data.shape)
            delta[:, k] = eps

            f_1 = qnn.forward(input_data + delta, weights)
            f_2 = qnn.forward(input_data - delta, weights)

            grad = (f_1 - f_2) / (2 * eps)
            input_grad_ = input_grad.reshape((batch_size, -1, qnn.num_inputs))[:, :, k].reshape(
                grad.shape
            )
            diff = input_grad_ - grad
            self.assertAlmostEqual(float(np.max(np.abs(diff))), 0.0, places=3)

        # test weight gradients
        eps = 1e-2
        for k in range(qnn.num_weights):
            delta = np.zeros(weights.shape)
            delta[k] = eps

            f_1 = qnn.forward(input_data, weights + delta)
            f_2 = qnn.forward(input_data, weights - delta)

            grad = (f_1 - f_2) / (2 * eps)
            weights_grad_ = weights_grad.reshape((batch_size, -1, qnn.num_weights))[
                :, :, k
            ].reshape(grad.shape)
            diff = weights_grad_ - grad
            self.assertAlmostEqual(float(np.max(np.abs(diff))), 0.0, places=3)

    def test_setters_getters(self):
        """Test Sampler QNN properties."""
        params = [Parameter("input1"), Parameter("weight1")]
        qc = QuantumCircuit(1)
        qc.h(0)
        qc.ry(params[0], 0)
        qc.rx(params[1], 0)
        qc.measure_all()
        sampler_qnn = SamplerQNN(
            circuit=qc,
            input_params=[params[0]],
            weight_params=[params[1]],
        )
        with self.subTest("Test input_params getter."):
            self.assertEqual(sampler_qnn.input_params, [params[0]])
        with self.subTest("Test weight_params getter."):
            self.assertEqual(sampler_qnn.weight_params, [params[1]])
        with self.subTest("Test input_gradients setter and getter."):
            self.assertFalse(sampler_qnn.input_gradients)
            sampler_qnn.input_gradients = True
            self.assertTrue(sampler_qnn.input_gradients)

    def test_no_parameters(self):
        """Test when some parameters are not set."""
        params = [Parameter("p0"), Parameter("p1")]
        qc = QuantumCircuit(1)
        qc.h(0)
        qc.ry(params[0], 0)
        qc.rx(params[1], 0)

        with self.subTest("no inputs"):
            sampler_qnn = SamplerQNN(
                circuit=qc,
                weight_params=params,
            )
            self._verify_qnn(sampler_qnn, 1, input_data=None, weights=[1.0, 2.0])

            sampler_qnn.input_gradients = True
            self._verify_qnn(sampler_qnn, 1, input_data=None, weights=[1.0, 2.0])

        with self.subTest("no weights"):
            sampler_qnn = SamplerQNN(
                circuit=qc,
                input_params=params,
            )
            self._verify_qnn(sampler_qnn, 1, input_data=[1.0, 2.0], weights=None)

            sampler_qnn.input_gradients = True
            self._verify_qnn(sampler_qnn, 1, input_data=[1.0, 2.0], weights=None)

        with self.subTest("no parameters"):
            qc = qc.assign_parameters([1.0, 2.0])

            sampler_qnn = SamplerQNN(
                circuit=qc,
            )

            self._verify_qnn(sampler_qnn, 1, input_data=None, weights=None)

            sampler_qnn.input_gradients = True
            self._verify_qnn(sampler_qnn, 1, input_data=None, weights=None)

    def test_qnn_qc_circuit_construction(self):
        """Test Sampler QNN properties and forward/backward pass for qnn_circuit construction"""
        num_qubits = 2
        feature_map = zz_feature_map(feature_dimension=num_qubits)
        ansatz = real_amplitudes(num_qubits=num_qubits, reps=1)

        def parity(x):
            return f"{bin(x)}".count("1") % 2

        qnn_qc, feature_map_params, ansatz_params = qnn_circuit(
            num_qubits=num_qubits, feature_map=feature_map, ansatz=ansatz
        )
        qc = QuantumCircuit(num_qubits)
        qc.compose(feature_map, inplace=True)
        qc.compose(ansatz, inplace=True)

        common_kwargs = dict(
            sampler=Sampler(default_shots=128, seed=123),
            interpret=parity,
            output_shape=2,
            input_gradients=True,
            pass_manager=generate_preset_pass_manager(backend=self.backend),
        )
        sampler_qc = SamplerQNN(
            circuit=qc,
            input_params=feature_map.parameters,
            weight_params=ansatz.parameters,
            **common_kwargs,
        )
        sampler_qnn_qc = SamplerQNN(
            circuit=qnn_qc,
            input_params=feature_map_params,
            weight_params=ansatz_params,
            **common_kwargs,
        )

        input_data = [1.0, 2.0]
        weights = [1, 2, 3, 4]

        with self.subTest("Test circuit properties."):
            self.assertEqual(sampler_qnn_qc.input_params, sampler_qc.input_params)
            self.assertEqual(sampler_qnn_qc.weight_params, sampler_qc.weight_params)

        with self.subTest("Test forward pass."):
            forward_qc = sampler_qc.forward(input_data=input_data, weights=weights)
            forward_qnn_qc = sampler_qnn_qc.forward(input_data=input_data, weights=weights)
            np.testing.assert_array_almost_equal(forward_qc, forward_qnn_qc)

        with self.subTest("Test backward pass."):
            backward_qc = sampler_qc.backward(input_data=input_data, weights=weights)
            backward_qnn_qc = sampler_qnn_qc.backward(input_data=input_data, weights=weights)
            # Test if input grad is identical
            np.testing.assert_array_almost_equal(backward_qc[0], backward_qnn_qc[0])
            # Test if weights grad is identical
            np.testing.assert_array_almost_equal(backward_qc[1], backward_qnn_qc[1])

    def test_pass_manager_measurements(self):
        """Noncontiguous physical qubits still write to the original classical bits."""
        pm = generate_preset_pass_manager(
            backend=self.backend, optimization_level=1, initial_layout=[5, 7]
        )
        angle = Parameter("x")
        for measured in (True, False):
            with self.subTest(measured=measured):
                circuit = QuantumCircuit(2)
                circuit.ry(angle, 0)
                if measured:
                    circuit.measure_all()
                qnn = SamplerQNN(
                    circuit=circuit,
                    input_params=[angle],
                    sampler=StatevectorSampler(default_shots=64, seed=17),
                    pass_manager=pm,
                    input_gradients=True,
                )
                rows = qnn.forward([[0], [np.pi]], [])
                np.testing.assert_array_equal(rows, [[1, 0, 0, 0], [0, 1, 0, 0]])
                grad, _ = qnn.backward([[np.pi / 2]], [])
                np.testing.assert_allclose(grad[0, :, 0], [-0.5, 0.5, 0, 0])
                self.assertEqual(circuit.num_clbits, 2 if measured else 0)

    def test_register_order(self):
        """Keep classical bit order for batched values and parameter shifts."""
        circuit = QuantumCircuit(2)
        circuit.add_register(ClassicalRegister(1, "left"), ClassicalRegister(1, "right"))
        circuit.ry(Parameter("x"), 0)
        circuit.measure([0, 1], [1, 0])
        self._check_readout(circuit, [0, 0, 1, 0])

    def test_unused_classical_bit(self):
        """A measurement into the second classical bit must not lose probability mass."""
        circuit = QuantumCircuit(1, 2)
        circuit.ry(Parameter("x"), 0)
        circuit.measure(0, 1)
        # Two classical bits give four outcomes, so the user says how to read them.
        self._check_readout(circuit, [0, 0, 1, 0], interpret=lambda x: x, output_shape=4)

    def test_measured_after_transpilation(self):
        """A full physical readout is read as it is, with an interpret function."""
        circuit = QuantumCircuit(2)
        circuit.ry(Parameter("x"), 0)
        pm = generate_preset_pass_manager(
            backend=self.backend, optimization_level=1, initial_layout=[7, 5]
        )
        physical = pm.run(circuit)
        physical.measure_all()
        # q0 is on the physical qubit 7: its outcome is 2**7 = 128 among the 256 of the chip.
        self._check_readout(physical, np.eye(256)[128], interpret=lambda x: x, output_shape=256)

    def _check_readout(self, circuit, at_pi, **kwargs):
        for sampler in (Sampler(), StatevectorSampler(default_shots=64, seed=17)):
            with self.subTest(sampler=type(sampler).__name__):
                qnn = SamplerQNN(
                    circuit=circuit,
                    input_params=list(circuit.parameters),
                    sampler=sampler,
                    input_gradients=True,
                    **kwargs,
                )
                at_zero = np.eye(len(at_pi))[0]
                rows = qnn.forward([[0], [np.pi]], [])
                np.testing.assert_array_equal(rows, [at_zero, at_pi])
                grad, _ = qnn.backward([[np.pi / 2]], [])
                np.testing.assert_allclose(grad[0, :, 0], (at_pi - at_zero) / 2)

    # ------------------------------------------------------------------------------------------
    # Measurements test
    # ------------------------------------------------------------------------------------------
    # The tests below check, for every way a circuit is measured (or not measured), that
    # SamplerQNN returns the right values and shapes. Each test is run with
    # three samplers, which come from three libraries that change independently.

    def _measurement_samplers(self, backend=None):
        """The three samplers each measurement test is run with."""
        backend = backend if backend is not None else self.backend
        return {
            "statevector": StatevectorSampler(default_shots=10000, seed=123),
            "qml_default": Sampler(),
            "runtime": SamplerV2(
                mode=backend,
                options=SamplerOptions(
                    default_shots=10000, simulator=SimulatorOptions(seed_simulator=123)
                ),
            ),
        }

    def _transpile_for_runtime(self, circuit, sampler_name):
        """Runtime refuses non-native gates, so a Runtime user transpiles the circuit first."""
        if sampler_name == "runtime" and circuit.layout is None:
            pass_manager = generate_preset_pass_manager(optimization_level=1, backend=self.backend)
            return pass_manager.run(circuit)
        return circuit

    def test_measurements_untranspiled_circuit(self):
        """The circuit is not transpiled and has no measurements."""
        x_circuit = QuantumCircuit(2)
        x_circuit.x(0)  # q0 = 1: the only outcome is "01", i.e. 1

        input_param, weight_param = Parameter("input"), Parameter("weight")
        circuit = QuantumCircuit(2)
        circuit.ry(input_param, 0)
        circuit.ry(weight_param, 1)
        circuit.cx(0, 1)

        # The expected results, computed once with the default sampler
        inputs, weights = np.array([[0.3], [1.2]]), np.array([0.8])
        reference = SamplerQNN(
            circuit=circuit,
            input_params=[input_param],
            weight_params=[weight_param],
            input_gradients=True,
        )
        expected_forward = reference.forward(inputs, weights)
        expected_input_grad, expected_weight_grad = reference.backward(inputs, weights)

        for name, sampler in self._measurement_samplers().items():
            with self.subTest("no parameters", sampler=name):
                qnn = SamplerQNN(
                    circuit=self._transpile_for_runtime(x_circuit, name), sampler=sampler
                )
                np.testing.assert_allclose(qnn.forward(None, None), [[0, 1, 0, 0]], atol=0.02)

            with self.subTest("with parameters", sampler=name):
                qnn = SamplerQNN(
                    circuit=self._transpile_for_runtime(circuit, name),
                    input_params=[input_param],
                    weight_params=[weight_param],
                    input_gradients=True,
                    sampler=sampler,
                )
                forward = qnn.forward(inputs, weights)
                input_grad, weight_grad = qnn.backward(inputs, weights)
                np.testing.assert_allclose(forward, expected_forward, atol=0.05)
                np.testing.assert_allclose(input_grad, expected_input_grad, atol=0.06)
                np.testing.assert_allclose(weight_grad, expected_weight_grad, atol=0.06)

    def test_measurements_with_pass_manager(self):
        """SamplerQNN transpiles the circuit with the given pass manager."""
        input_param, weight_param = Parameter("input"), Parameter("weight")
        circuit = QuantumCircuit(2)
        circuit.ry(input_param, 0)
        circuit.ry(weight_param, 1)
        circuit.cx(0, 1)

        # The expected results: the same circuit, not transpiled
        inputs, weights = np.array([[0.3], [1.2]]), np.array([0.8])
        reference = SamplerQNN(
            circuit=circuit,
            input_params=[input_param],
            weight_params=[weight_param],
            input_gradients=True,
        )
        expected_forward = reference.forward(inputs, weights)
        expected_input_grad, expected_weight_grad = reference.backward(inputs, weights)

        pass_manager = generate_preset_pass_manager(
            optimization_level=1, backend=self.backend, initial_layout=[5, 7]  # q0 -> 5, q1 -> 7
        )
        for name, sampler in self._measurement_samplers().items():
            with self.subTest("layout chosen by the user", sampler=name):
                qnn = SamplerQNN(
                    circuit=circuit,
                    input_params=[input_param],
                    weight_params=[weight_param],
                    input_gradients=True,
                    sampler=sampler,
                    pass_manager=pass_manager,
                )
                forward = qnn.forward(inputs, weights)
                input_grad, weight_grad = qnn.backward(inputs, weights)
                np.testing.assert_allclose(forward, expected_forward, atol=0.05)
                np.testing.assert_allclose(input_grad, expected_input_grad, atol=0.06)
                np.testing.assert_allclose(weight_grad, expected_weight_grad, atol=0.06)

            with self.subTest("circuit already transpiled", sampler=name):
                qnn = SamplerQNN(
                    circuit=pass_manager.run(circuit),
                    input_params=[input_param],
                    weight_params=[weight_param],
                    input_gradients=True,
                    sampler=sampler,
                    pass_manager=pass_manager,
                )
                forward = qnn.forward(inputs, weights)
                input_grad, weight_grad = qnn.backward(inputs, weights)
                np.testing.assert_allclose(forward, expected_forward, atol=0.05)
                np.testing.assert_allclose(input_grad, expected_input_grad, atol=0.06)
                np.testing.assert_allclose(weight_grad, expected_weight_grad, atol=0.06)

        # Only qubits 5 and 7 are connected, so the transpiler has to choose them
        pair_backend = GenericBackendV2(
            num_qubits=8, coupling_map=[[5, 7], [7, 5]], noise_info=False, seed=123
        )
        pass_manager = generate_preset_pass_manager(optimization_level=1, backend=pair_backend)
        for name, sampler in self._measurement_samplers(pair_backend).items():
            with self.subTest("layout chosen by the transpiler", sampler=name):
                qnn = SamplerQNN(
                    circuit=circuit,
                    input_params=[input_param],
                    weight_params=[weight_param],
                    input_gradients=True,
                    sampler=sampler,
                    pass_manager=pass_manager,
                )
                self.assertEqual(sorted(qnn.circuit.layout.final_index_layout()), [5, 7])
                forward = qnn.forward(inputs, weights)
                input_grad, weight_grad = qnn.backward(inputs, weights)
                np.testing.assert_allclose(forward, expected_forward, atol=0.05)
                np.testing.assert_allclose(input_grad, expected_input_grad, atol=0.06)
                np.testing.assert_allclose(weight_grad, expected_weight_grad, atol=0.06)

    def test_measurements_transpiled_circuit(self):
        """The user transpiles the circuit, without measurements."""
        input_param, weight_param = Parameter("input"), Parameter("weight")
        circuit = QuantumCircuit(2)
        circuit.ry(input_param, 0)
        circuit.ry(weight_param, 1)
        circuit.cx(0, 1)

        # The expected results: the same circuit, not transpiled
        inputs, weights = np.array([[0.3], [1.2]]), np.array([0.8])
        reference = SamplerQNN(
            circuit=circuit,
            input_params=[input_param],
            weight_params=[weight_param],
            input_gradients=True,
        )
        expected_forward = reference.forward(inputs, weights)
        expected_input_grad, expected_weight_grad = reference.backward(inputs, weights)

        pass_manager = generate_preset_pass_manager(
            optimization_level=1, backend=self.backend, initial_layout=[5, 7]  # q0 -> 5, q1 -> 7
        )
        isa_circuit = pass_manager.run(circuit)
        for name, sampler in self._measurement_samplers().items():
            with self.subTest("layout chosen by the user", sampler=name):
                qnn = SamplerQNN(
                    circuit=isa_circuit,
                    input_params=[input_param],
                    weight_params=[weight_param],
                    input_gradients=True,
                    sampler=sampler,
                )
                forward = qnn.forward(inputs, weights)
                input_grad, weight_grad = qnn.backward(inputs, weights)
                np.testing.assert_allclose(forward, expected_forward, atol=0.05)
                np.testing.assert_allclose(input_grad, expected_input_grad, atol=0.06)
                np.testing.assert_allclose(weight_grad, expected_weight_grad, atol=0.06)

            if _optionals.HAS_SPARSE:
                with self.subTest("layout chosen by the user, sparse output", sampler=name):
                    qnn = SamplerQNN(
                        circuit=isa_circuit,
                        input_params=[input_param],
                        weight_params=[weight_param],
                        input_gradients=True,
                        sampler=sampler,
                        sparse=True,
                    )
                    # sparse arrays are turned into regular arrays to be compared
                    forward = qnn.forward(inputs, weights).todense()
                    input_grad, weight_grad = qnn.backward(inputs, weights)
                    np.testing.assert_allclose(forward, expected_forward, atol=0.05)
                    np.testing.assert_allclose(input_grad.todense(), expected_input_grad, atol=0.06)
                    np.testing.assert_allclose(
                        weight_grad.todense(), expected_weight_grad, atol=0.06
                    )

        # Every qubit interacts with the two others (a triangle), which cannot fit on a
        # line of qubits: the transpiler has to add SWAP gates, so the qubits move.
        input_param = Parameter("input")
        weight_1, weight_2 = Parameter("weight_1"), Parameter("weight_2")
        triangle = QuantumCircuit(3)
        triangle.ry(input_param, 0)
        triangle.ry(weight_1, 1)
        triangle.ry(weight_2, 2)
        triangle.cx(0, 2)
        triangle.cx(2, 1)
        triangle.cx(0, 1)

        # The expected results: the same circuit, not transpiled
        triangle_weights = np.array([0.8, 1.7])
        reference = SamplerQNN(
            circuit=triangle,
            input_params=[input_param],
            weight_params=[weight_1, weight_2],
            input_gradients=True,
        )
        expected_forward = reference.forward(inputs, triangle_weights)
        expected_input_grad, expected_weight_grad = reference.backward(inputs, triangle_weights)

        line_backend = GenericBackendV2(
            num_qubits=8, coupling_map=CouplingMap.from_line(8), noise_info=False, seed=123
        )
        pass_manager = generate_preset_pass_manager(
            optimization_level=1, backend=line_backend, seed_transpiler=1
        )
        isa_triangle = pass_manager.run(triangle)
        self.assertNotEqual(  # the qubits really moved
            isa_triangle.layout.initial_index_layout(filter_ancillas=True),
            isa_triangle.layout.final_index_layout(filter_ancillas=True),
        )
        for name, sampler in self._measurement_samplers(line_backend).items():
            with self.subTest("layout chosen by the transpiler, qubits move", sampler=name):
                qnn = SamplerQNN(
                    circuit=isa_triangle,
                    input_params=[input_param],
                    weight_params=[weight_1, weight_2],
                    input_gradients=True,
                    sampler=sampler,
                )
                forward = qnn.forward(inputs, triangle_weights)
                input_grad, weight_grad = qnn.backward(inputs, triangle_weights)
                np.testing.assert_allclose(forward, expected_forward, atol=0.05)
                np.testing.assert_allclose(input_grad, expected_input_grad, atol=0.06)
                np.testing.assert_allclose(weight_grad, expected_weight_grad, atol=0.06)

    def test_measurements_measured_before_transpilation(self):
        """The user measures all the qubits, then the circuit is transpiled."""
        pass_manager = generate_preset_pass_manager(
            optimization_level=1, backend=self.backend, initial_layout=[5, 7]  # q0 -> 5, q1 -> 7
        )

        bell = QuantumCircuit(2)  # "00" and "11", each with probability 1/2
        bell.h(0)
        bell.cx(0, 1)
        bell.measure_all()

        input_param, weight_param = Parameter("input"), Parameter("weight")
        circuit = QuantumCircuit(2)
        circuit.ry(input_param, 0)
        circuit.ry(weight_param, 1)
        circuit.cx(0, 1)
        circuit.measure_all()

        # The expected results: the same circuit, not transpiled
        inputs, weights = np.array([[0.3], [1.2]]), np.array([0.8])
        reference = SamplerQNN(
            circuit=circuit,
            input_params=[input_param],
            weight_params=[weight_param],
            input_gradients=True,
        )
        expected_forward = reference.forward(inputs, weights)
        expected_input_grad, expected_weight_grad = reference.backward(inputs, weights)

        crossed = QuantumCircuit(2, 2)
        crossed.x(0)
        crossed.measure([0, 1], [1, 0])  # q0 goes to classical bit 1, q1 to classical bit 0

        for name, sampler in self._measurement_samplers().items():
            with self.subTest("transpiled by the user (#1040)", sampler=name):
                qnn = SamplerQNN(circuit=pass_manager.run(bell), sampler=sampler)
                np.testing.assert_allclose(qnn.forward(None, None), [[0.5, 0, 0, 0.5]], atol=0.05)

            with self.subTest("transpiled by SamplerQNN (issue #1076)", sampler=name):
                qnn = SamplerQNN(
                    circuit=circuit,
                    input_params=[input_param],
                    weight_params=[weight_param],
                    input_gradients=True,
                    sampler=sampler,
                    pass_manager=pass_manager,
                )
                forward = qnn.forward(inputs, weights)
                input_grad, weight_grad = qnn.backward(inputs, weights)
                np.testing.assert_allclose(forward, expected_forward, atol=0.05)
                np.testing.assert_allclose(input_grad, expected_input_grad, atol=0.06)
                np.testing.assert_allclose(weight_grad, expected_weight_grad, atol=0.06)

            with self.subTest("classical bits in the user's order", sampler=name):
                qnn = SamplerQNN(circuit=pass_manager.run(crossed), sampler=sampler)
                # q0 = 1 is stored in classical bit 1: the outcome is "10", i.e. 2
                np.testing.assert_allclose(qnn.forward(None, None), [[0, 0, 1, 0]], atol=0.02)

    def test_measurements_partial(self):
        """The user measures only some of the qubits, then transpiles."""
        circuit = QuantumCircuit(2, 1)
        circuit.x(0)
        circuit.measure(0, 0)  # only q0 is measured: 2 possible outcomes

        pass_manager = generate_preset_pass_manager(
            optimization_level=1, backend=self.backend, initial_layout=[5, 7]  # q0 -> 5, q1 -> 7
        )
        isa_circuit = pass_manager.run(circuit)
        for name, sampler in self._measurement_samplers().items():
            with self.subTest("only q0 measured", sampler=name):
                qnn = SamplerQNN(circuit=isa_circuit, sampler=sampler)
                np.testing.assert_allclose(qnn.forward(None, None), [[0, 1, 0, 0]], atol=0.02)

    def test_measurements_measure_all_after_transpilation(self):
        """The user transpiles, then measures every qubit of the backend."""
        circuit = QuantumCircuit(2)
        circuit.x(0)  # q0 = 1: the only outcome is "01", i.e. 1

        pass_manager = generate_preset_pass_manager(
            optimization_level=1, backend=self.backend, initial_layout=[5, 7]  # q0 -> 5, q1 -> 7
        )
        isa_circuit = pass_manager.run(circuit)
        isa_circuit.measure_all()  # 8 qubits measured: 256 possible outcomes

        # q0 = 1 is on the physical qubit 5: the outcome of the chip is "00100000", i.e. 2**5 = 32
        expected = np.zeros((1, 256))
        expected[0, 32] = 1

        for name, sampler in self._measurement_samplers().items():
            with self.subTest("no interpret", sampler=name):
                with self.assertRaisesRegex(QiskitMachineLearningError, "256 possible outcomes"):
                    SamplerQNN(circuit=isa_circuit, sampler=sampler)

            with self.subTest("interpret that keeps the whole chip", sampler=name):
                qnn = SamplerQNN(
                    circuit=isa_circuit,
                    sampler=sampler,
                    interpret=lambda outcome: outcome,  # one output entry per outcome of the chip
                    output_shape=256,
                )
                np.testing.assert_allclose(qnn.forward(None, None), expected, atol=0.02)

            with self.subTest("interpret removed afterwards", sampler=name):
                qnn = SamplerQNN(
                    circuit=isa_circuit,
                    sampler=sampler,
                    interpret=lambda outcome: outcome,
                    output_shape=256,
                )
                with self.assertRaisesRegex(QiskitMachineLearningError, "256 possible outcomes"):
                    qnn.set_interpret(None)
                # the rejected call must leave the network unchanged
                np.testing.assert_allclose(qnn.forward(None, None), expected, atol=0.02)

    def test_measurements_physical_qubits_after_transpilation(self):
        """The user transpiles, then measures chosen qubits of the backend."""
        circuit = QuantumCircuit(2)
        circuit.x(0)  # q0 = 1: the only outcome is "01", i.e. 1

        pass_manager = generate_preset_pass_manager(
            optimization_level=1, backend=self.backend, initial_layout=[5, 7]  # q0 -> 5, q1 -> 7
        )
        isa_circuit = pass_manager.run(circuit)

        two_bits = isa_circuit.copy()
        register = ClassicalRegister(2, "c")
        two_bits.add_register(register)
        two_bits.measure([5, 7], register)  # q0 and q1

        three_bits = isa_circuit.copy()
        register = ClassicalRegister(3, "c")
        three_bits.add_register(register)
        three_bits.measure([5, 7, 0], register)  # q0, q1 and the physical qubit 0

        for name, sampler in self._measurement_samplers().items():
            with self.subTest("q0 and q1 measured", sampler=name):
                qnn = SamplerQNN(circuit=two_bits, sampler=sampler)
                np.testing.assert_allclose(qnn.forward(None, None), [[0, 1, 0, 0]], atol=0.02)

            with self.subTest("an extra qubit, no interpret", sampler=name):
                with self.assertRaisesRegex(QiskitMachineLearningError, "8 possible outcomes"):
                    SamplerQNN(circuit=three_bits, sampler=sampler)

            with self.subTest("an extra qubit, with interpret", sampler=name):
                qnn = SamplerQNN(
                    circuit=three_bits,
                    sampler=sampler,
                    interpret=lambda outcome: outcome,  # one output entry per outcome of the 3 bits
                    output_shape=8,
                )
                # q0 = 1 in classical bit 0, q1 = 0 and qubit 0 = 0: the outcome is "001", i.e. 1
                np.testing.assert_allclose(
                    qnn.forward(None, None), [[0, 1, 0, 0, 0, 0, 0, 0]], atol=0.02
                )

    def test_measurements_register_names(self):
        """The measurements are stored in classical registers that are not called "meas"."""
        input_param, weight_param = Parameter("input"), Parameter("weight")
        circuit = QuantumCircuit(2)
        circuit.ry(input_param, 0)
        circuit.ry(weight_param, 1)
        circuit.cx(0, 1)

        named = circuit.copy()  # copies: the original circuit stays without measurements
        register = ClassicalRegister(2, "c")
        named.add_register(register)
        named.measure([0, 1], register)

        split = circuit.copy()
        register_a, register_b = ClassicalRegister(1, "a"), ClassicalRegister(1, "b")
        split.add_register(register_a)
        split.add_register(register_b)
        split.measure(0, register_a[0])
        split.measure(1, register_b[0])

        # The expected results: the same circuit, measured by SamplerQNN with measure_all()
        inputs, weights = np.array([[0.3], [1.2]]), np.array([0.8])
        reference = SamplerQNN(
            circuit=circuit,
            input_params=[input_param],
            weight_params=[weight_param],
            input_gradients=True,
        )
        expected_forward = reference.forward(inputs, weights)
        expected_input_grad, expected_weight_grad = reference.backward(inputs, weights)

        for name, sampler in self._measurement_samplers().items():
            with self.subTest("one register called 'c'", sampler=name):
                qnn = SamplerQNN(
                    circuit=self._transpile_for_runtime(named, name),
                    input_params=[input_param],
                    weight_params=[weight_param],
                    input_gradients=True,
                    sampler=sampler,
                )
                forward = qnn.forward(inputs, weights)
                input_grad, weight_grad = qnn.backward(inputs, weights)
                np.testing.assert_allclose(forward, expected_forward, atol=0.05)
                np.testing.assert_allclose(input_grad, expected_input_grad, atol=0.06)
                np.testing.assert_allclose(weight_grad, expected_weight_grad, atol=0.06)

            with self.subTest("two registers 'a' and 'b'", sampler=name):
                qnn = SamplerQNN(
                    circuit=self._transpile_for_runtime(split, name),
                    input_params=[input_param],
                    weight_params=[weight_param],
                    input_gradients=True,
                    sampler=sampler,
                )
                forward = qnn.forward(inputs, weights)
                input_grad, weight_grad = qnn.backward(inputs, weights)
                np.testing.assert_allclose(forward, expected_forward, atol=0.05)
                np.testing.assert_allclose(input_grad, expected_input_grad, atol=0.06)
                np.testing.assert_allclose(weight_grad, expected_weight_grad, atol=0.06)

    def test_interpret_out_of_bounds(self):
        """The interpret function returns an index that does not exist in the output."""
        x_circuit = QuantumCircuit(2)
        x_circuit.x(0)  # q0 = 1: the only outcome is "01", i.e. 1

        input_param, weight_param = Parameter("input"), Parameter("weight")
        circuit = QuantumCircuit(2)
        circuit.ry(input_param, 0)
        circuit.ry(weight_param, 1)
        circuit.cx(0, 1)

        for name, sampler in self._measurement_samplers().items():
            with self.subTest("index too large", sampler=name):
                qnn = SamplerQNN(
                    circuit=self._transpile_for_runtime(x_circuit, name),
                    sampler=sampler,
                    interpret=lambda _: 5,
                    output_shape=4,
                )
                with self.assertRaisesRegex(QiskitMachineLearningError, "does not fit"):
                    qnn.forward(None, None)

            with self.subTest("negative index", sampler=name):
                qnn = SamplerQNN(
                    circuit=self._transpile_for_runtime(x_circuit, name),
                    sampler=sampler,
                    interpret=lambda _: -1,
                    output_shape=4,
                )
                with self.assertRaisesRegex(QiskitMachineLearningError, "does not fit"):
                    qnn.forward(None, None)

            with self.subTest("in the gradient", sampler=name):
                qnn = SamplerQNN(
                    circuit=self._transpile_for_runtime(circuit, name),
                    input_params=[input_param],
                    weight_params=[weight_param],
                    sampler=sampler,
                    interpret=lambda _: 5,
                    output_shape=4,
                )
                with self.assertRaisesRegex(QiskitMachineLearningError, "does not fit"):
                    qnn.backward([[0.3]], [0.8])
