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

"""A Neural Network implementation based on the Sampler primitive."""

from __future__ import annotations

import logging
from numbers import Integral
from typing import Callable, Iterable, Sequence, cast

import numpy as np
from qiskit.circuit import ClassicalRegister, Parameter, QuantumCircuit
from qiskit.primitives import (
    BaseSamplerV2,
    PrimitiveResult,
    SamplerPubResult,
)
from qiskit.transpiler.passmanager import BasePassManager

from qiskit_machine_learning.primitives import QMLSampler as Sampler
import qiskit_machine_learning.optionals as _optionals

from ..exceptions import QiskitMachineLearningError
from ..gradients import (
    BaseSamplerGradient,
    ParamShiftSamplerGradient,
    SamplerGradientResult,
)
from .neural_network import NeuralNetwork

if _optionals.HAS_SPARSE:
    # pylint: disable=import-error
    from sparse import SparseArray
else:

    class SparseArray:  # type: ignore
        """Empty SparseArray class
        Replacement if sparse.SparseArray is not present.
        """

        pass


logger = logging.getLogger(__name__)


class SamplerQNN(NeuralNetwork):
    """A neural network implementation based on the Sampler primitive.

    The ``SamplerQNN`` is a neural network that takes in a parametrized quantum circuit
    with designated parameters for input data and/or weights and translates the quasi-probabilities
    estimated by the :class:`~qiskit.primitives.Sampler` primitive into predicted classes. Quite
    often, a combined quantum circuit is used. Such a circuit is built from two circuits:
    a feature map, it provides input parameters for the network, and an ansatz (weight parameters).

    The output can be set up in different formats, and an optional post-processing step
    can be used to interpret or map the sampler's raw output in a particular context (e.g. mapping
    the resulting bitstring to match the number of classes) via an ``interpret`` function.

    The measurements of the circuit are handled as follows.

    * **Circuit without measurements:** ``SamplerQNN`` measures the qubits of the circuit, so
      that each bit-string has one bit per qubit, in the order of the qubits. If the circuit is
      transpiled, its qubits are measured on the physical qubits where they are at the end of
      the circuit, so the bit-strings are the same as for the circuit before transpilation.
    * **Circuit with measurements:** the measurements are kept as they are, and each bit-string
      is read as it is. For example, if a transpiled circuit is measured with ``measure_all()``,
      the bit-strings describe all the qubits of the backend.

    The ``output_shape`` parameter defines the shape of the output array after applying the
    interpret function, and can be set following the guidelines below.

    * **Default behavior:** if no interpret function is provided, the default output_shape is
      ``2**num_qubits``, where ``num_qubits`` is the number of qubits of the circuit before
      transpilation. This corresponds to the number of possible bit-strings when these qubits
      are measured. If the circuit measures more classical bits than that, an error is raised,
      and an interpret function and an ``output_shape`` must be provided.
    * **Custom interpret function:** when using a custom interpret function, you must specify
      ``output_shape`` to match the expected output of the interpret function. For instance, if
      your interpret function maps bit-strings to two classes, you should set ``output_shape=2``.
    * **Number of classical bits:** to keep one output entry per measured outcome, for example
      when the circuit measures more classical bits than it has qubits, set
      ``interpret=lambda x: x`` and ``output_shape=2**circuit.num_clbits``.
    * **Tuple shape:** if the interpret function returns a tuple, ``output_shape`` should be a
      ``tuple`` that matches the dimensions of the interpreted output.

    In this example, the network maps the output of the quantum circuit to two classes via a custom
    ``interpret`` function:


    .. code-block:: python

        from qiskit import QuantumCircuit
        from qiskit.circuit.library import zz_feature_map, real_amplitudes
        from qiskit_machine_learning.circuit.library import qnn_circuit
        from qiskit_machine_learning.neural_networks import SamplerQNN

        num_qubits = 2

        # Define a custom interpret function that calculates the parity of the bitstring
        def parity(x):
            return f"{bin(x)}".count("1") % 2

        # Example 1: Using the qnn_circuit
        # qnn_circuit automatically combines a feature map and an ansatz into a single circuit
        qnn_qc, fm_params, anz_params = qnn_circuit(num_qubits)

        qnn = SamplerQNN(
            circuit=qnn_qc,
            input_params=fm_params,
            weight_params=anz_params,
            interpret=parity,
            output_shape=2  # Reshape by the number of classical registers
        )

        # Do a forward pass with input data and custom weights
        qnn.forward(input_data=[1, 2], weights=[1, 2, 3, 4, 5, 6, 7, 8])

        # Example 2: Explicitly specifying the feature map and ansatz
        # Create a feature map and an ansatz separately
        feature_map = zz_feature_map(feature_dimension=num_qubits)
        ansatz = real_amplitudes(num_qubits=num_qubits)

        # Compose the feature map and ansatz manually
        qc = QuantumCircuit(num_qubits)
        qc.compose(feature_map, inplace=True)
        qc.compose(ansatz, inplace=True)

        qnn = SamplerQNN(
            circuit=qc,  # Note that this is a QuantumCircuit instance
            input_params=feature_map.parameters,
            weight_params=ansatz.parameters,
            interpret=parity,
            output_shape=2  # Reshape by the number of classical registers
        )

        # Perform a forward pass with input data and weights
        qnn.forward(input_data=[1, 2], weights=[1, 2, 3, 4, 5, 6, 7, 8])


    The following attributes can be set via the constructor but can also be read and
    updated once the SamplerQNN object has been constructed.

    Attributes:

        sampler (BaseSampler): The sampler primitive used to compute the neural network's
          results. If not provided, a default instance of the reference sampler defined by
          :class:`~qiskit.primitives.Sampler` will be used.
        gradient (BaseSamplerGradient): An optional sampler gradient used for the backward
          pass. If not provided, a default instance of
          :class:`~qiskit_machine_learning.gradients.ParamShiftSamplerGradient` will be used.
    """

    def __init__(
        self,
        *,
        circuit: QuantumCircuit,
        sampler: BaseSamplerV2 | None = None,
        input_params: Sequence[Parameter] | None = None,
        weight_params: Sequence[Parameter] | None = None,
        sparse: bool = False,
        interpret: Callable[[int], int | tuple[int, ...]] | None = None,
        output_shape: int | tuple[int, ...] | None = None,
        gradient: BaseSamplerGradient | None = None,
        input_gradients: bool = False,
        pass_manager: BasePassManager | None = None,
    ):
        r"""
        Args:
            circuit: The parametrized quantum
                circuit that generates the samples of this network.
            sampler: The sampler primitive used to compute the neural network's results. If
                ``None`` is given, a default instance of the reference sampler defined by
                :class:`~qiskit_machine_learning.primitives.Sampler` will be used.
            input_params: The parameters of the circuit corresponding to the input.
            weight_params: The parameters of the circuit corresponding to the trainable weights.
            interpret: A callable that maps the measured integer to another unsigned integer or tuple
                of unsigned integers. These are used as new indices for the (potentially sparse)
                output array. If the interpret function is ``None``, then an identity function will be
                used by this neural network: ``lambda x: x`` (default).
            output_shape: The output shape of the custom interpretation. It is ignored if no custom
                interpret method is provided, in which case the shape is ``2**num_qubits``, where
                ``num_qubits`` is the number of qubits of the circuit before transpilation.
            gradient: An optional sampler gradient to be used for the backward pass. If ``None`` is
                given, a default instance of
                :class:`~qiskit_machine_learning.gradients.ParamShiftSamplerGradient` will be used.
            input_gradients: Determines whether to compute gradients with respect to input data. Note
                that this parameter is ``False`` by default, and must be explicitly set to ``True``
                for a proper gradient computation when using
                :class:`~qiskit_machine_learning.connectors.TorchConnector`.
            pass_manager: The pass manager to transpile the circuits, if necessary.
                Defaults to ``None``, as some primitives do not need transpiled circuits. The
                circuit is transpiled once, when the network is created, and the default
                gradient runs the transpiled circuit as it is.
        Raises:
            QiskitMachineLearningError: Invalid parameter values, or, without an interpret
                function, a circuit whose measured outcomes do not fit the output shape.
        """
        # Set primitive, provide default
        if sampler is None:
            sampler = Sampler()

        self.sampler = sampler
        if hasattr(circuit.layout, "_input_qubit_count"):
            self.num_virtual_qubits = circuit.layout._input_qubit_count
        else:
            if pass_manager is None:
                self.num_virtual_qubits = circuit.num_qubits
            else:
                circuit = pass_manager.run(circuit)
                if hasattr(circuit.layout, "_input_qubit_count"):
                    self.num_virtual_qubits = circuit.layout._input_qubit_count
                else:
                    self.num_virtual_qubits = circuit.num_qubits

        self._org_circuit = circuit

        self._input_params = list(input_params) if input_params is not None else []
        self._weight_params = list(weight_params) if weight_params is not None else []

        if sparse:
            _optionals.HAS_SPARSE.require_now("DOK")

        self._interpret = interpret
        self.set_interpret(interpret, output_shape)

        # Set gradient
        if gradient is None:
            # The circuit is already transpiled at this point if it needs to be, so the
            # gradient must execute it as is and never transpile it a second time.
            gradient = ParamShiftSamplerGradient(sampler=self.sampler)
        self.gradient = gradient

        self._input_gradients = input_gradients

        super().__init__(
            num_inputs=len(self._input_params),
            num_weights=len(self._weight_params),
            sparse=sparse,
            output_shape=self._output_shape,
            input_gradients=self._input_gradients,
        )

        if len(circuit.clbits) == 0:
            # No measurements given: measure the circuit's own (virtual) qubits only.
            circuit = self._add_measurements(circuit)
        # Otherwise the user's measurements are used as they are.
        self._circuit = self._reparameterize_circuit(circuit, input_params, weight_params)
        self._check_outcomes_fit_output(self._output_shape, self._custom_interpret)

    @staticmethod
    def _add_measurements(circuit: QuantumCircuit) -> QuantumCircuit:
        """Measure only the circuit's virtual qubits, in virtual-qubit order.

        If the circuit has been transpiled, the virtual qubits are measured on the physical
        qubits given by its final layout so that the measured bitstrings have one bit per
        virtual qubit, just as they do without transpilation.
        """
        circuit = circuit.copy()
        if circuit.layout is None:
            circuit.measure_all()
            return circuit
        positions = circuit.layout.final_index_layout(filter_ancillas=True)
        creg = ClassicalRegister(len(positions), "meas")
        circuit.add_register(creg)
        circuit.barrier(positions)
        for index, position in enumerate(positions):
            circuit.measure(position, creg[index])
        return circuit

    def _check_outcomes_fit_output(
        self, output_shape: tuple[int, ...], custom_interpret: bool
    ) -> None:
        """Without a custom interpret function, every measured outcome needs its own entry."""
        if not hasattr(self, "_circuit") or custom_interpret:
            return
        num_outcomes = 2**self._circuit.num_clbits
        if num_outcomes > output_shape[0]:
            raise QiskitMachineLearningError(
                f"The circuit measures {self._circuit.num_clbits} classical bits, which gives "
                f"{num_outcomes} possible outcomes, but the output shape is {output_shape}. "
                "Provide an interpret function and an output_shape, or remove the measurements "
                "so that SamplerQNN measures the circuit's qubits itself."
            )

    @property
    def circuit(self) -> QuantumCircuit:
        """Returns the underlying quantum circuit."""
        return self._org_circuit

    @property
    def input_params(self) -> Sequence[Parameter]:
        """Returns the list of input parameters."""
        return self._input_params

    @property
    def weight_params(self) -> Sequence[Parameter]:
        """Returns the list of trainable weights parameters."""
        return self._weight_params

    @property
    def interpret(self) -> Callable[[int], int | tuple[int, ...]] | None:
        """Returns interpret function to be used by the neural network. If it is not set in
        the constructor or can not be implicitly derived, then ``None`` is returned."""
        return self._interpret

    def set_interpret(
        self,
        interpret: Callable[[int], int | tuple[int, ...]] | None = None,
        output_shape: int | tuple[int, ...] | None = None,
    ) -> None:
        """Change ``interpret`` and corresponding ``output_shape``.

        Args:
            interpret: A callable that maps the measured integer to another unsigned integer or
                tuple of unsigned integers. See constructor for more details.
            output_shape: The output shape of the custom interpretation. It is ignored if no custom
                interpret method is provided, in which case the shape is ``2**num_qubits``, where
                ``num_qubits`` is the number of qubits of the circuit before transpilation.
        Raises:
            QiskitMachineLearningError: If, without an interpret function, the measured outcomes
                of the circuit do not fit the output shape. In this case, the network is not
                changed.
        """

        # derive target values to be used in computations
        output_shape_ = self._compute_output_shape(interpret, output_shape)
        # Check before changing anything, so that a rejected call leaves the network unchanged
        self._check_outcomes_fit_output(output_shape_, interpret is not None)
        self._output_shape = output_shape_
        self._custom_interpret = interpret is not None
        self._interpret = interpret if interpret is not None else lambda x: x

    def _compute_output_shape(
        self,
        interpret: Callable[[int], int | tuple[int, ...]] | None = None,
        output_shape: int | tuple[int, ...] | None = None,
    ) -> tuple[int, ...]:
        """Validate and compute the output shape.
        Raises:
            QiskitMachineLearningError: If no output shape is given.
            QiskitMachineLearningError: If an invalid ``sampler``provided.
        """

        # This definition is required by mypy
        output_shape_: tuple[int, ...] = (-1,)

        if interpret is not None:
            if output_shape is None:
                raise QiskitMachineLearningError(
                    "No output shape given, but it's required when using custom interpret function."
                )
            if isinstance(output_shape, Integral):
                output_shape = int(output_shape)
                output_shape_ = (output_shape,)
            else:
                output_shape_ = output_shape  # type: ignore
        else:
            if output_shape is not None:
                # Warn user that output_shape parameter will be ignored
                logger.warning(
                    "No interpret function given, output_shape will be automatically "
                    "determined as 2^num_virtual_qubits."
                )
            output_shape_ = (2**self.num_virtual_qubits,)
        return output_shape_

    def _postprocess(
        self, num_samples: int, result: PrimitiveResult[SamplerPubResult]
    ) -> np.ndarray | SparseArray:
        """
        Post-processing during forward pass of the network.
        """

        # allocate
        if self._sparse:
            from sparse import DOK

            prob = DOK((num_samples, *self._output_shape))
        else:
            prob = np.zeros((num_samples, *self._output_shape))

        pub = result[0]

        def _key_to_int(k):
            """helper: convert key to integer index robustly"""
            if isinstance(k, (int, np.integer)):
                return int(k)

            if isinstance(k, str):
                # handle spaced bit strings if any
                s = k.replace(" ", "")  # pylint: disable=invalid-name

                if s.startswith("0x") or s.startswith("0X"):
                    return int(s, 16)
                if s.startswith("0b") or s.startswith("0B"):
                    return int(s, 2)
                # if looks like a binary string, treat as base-2
                if set(s) <= {"0", "1"}:
                    return int(s, 2)
                return int(s)  # decimal string

            # last resort
            return int(k)

        # The counts of all classical registers, one entry per parameter set (sample).
        data = pub.join_data()
        for i in range(num_samples):
            # BitArray (any SamplerV2) and ExactProbNDArray (QMLSampler) both expose a shape
            if len(getattr(data, "shape", ())) > 0:
                counts_i = data.get_counts(i)
            else:
                counts_i = data.get_counts()

            total_shots = sum(counts_i.values())
            if total_shots == 0:
                continue

            # Each bit-string is read as it is: SamplerQNN measured the circuit's qubits itself,
            # or the user defined the measurements. No outcome is discarded.
            probs_i: dict[int, float] = {}
            for k, v in counts_i.items():
                key_int = _key_to_int(k)
                probs_i[key_int] = probs_i.get(key_int, 0) + v / total_shots

            # map through interpret and write ONLY row i
            for k_int, value in probs_i.items():
                key = self._interpret(k_int)
                if isinstance(key, Integral):
                    idx = (int(key),)
                else:
                    idx = tuple(cast(Iterable[int], key))
                self._check_index_fits_output(k_int, idx)

                if self._sparse:
                    prob[(i, *idx)] += value
                else:
                    prob[(i, *idx)] += value

        return prob.to_coo() if self._sparse else prob

    def _check_index_fits_output(self, outcome: int, idx: tuple[int, ...]) -> None:
        """Raise a clear error if the interpreted outcome has no entry in the output."""
        if any(not 0 <= i < dim for i, dim in zip(idx, self._output_shape)):
            raise QiskitMachineLearningError(
                f"Outcome {outcome} is interpreted as {idx}, which does not fit the output shape "
                f"{self._output_shape}. Check the interpret function and the output_shape."
            )

    def _postprocess_gradient(
        self, num_samples: int, results: SamplerGradientResult
    ) -> tuple[np.ndarray | SparseArray | None, np.ndarray | SparseArray]:
        """
        Post-processing during backward pass of the network.
        """

        if self._sparse:
            # pylint: disable=import-error
            from sparse import DOK

            input_grad = (
                DOK((num_samples, *self._output_shape, self._num_inputs))
                if self._input_gradients
                else None
            )
            weights_grad = DOK((num_samples, *self._output_shape, self._num_weights))
        else:
            input_grad = (
                np.zeros((num_samples, *self._output_shape, self._num_inputs))
                if self._input_gradients
                else None
            )
            weights_grad = np.zeros((num_samples, *self._output_shape, self._num_weights))

        if self._input_gradients:
            num_grad_vars = self._num_inputs + self._num_weights
        else:
            num_grad_vars = self._num_weights

        for sample in range(num_samples):
            for i in range(num_grad_vars):
                grad = results.gradients[sample][i]
                for k, val in grad.items():
                    # get index for input or weights gradients
                    if self._input_gradients:
                        grad_index = i if i < self._num_inputs else i - self._num_inputs
                    else:
                        grad_index = i

                    # interpret integer and construct key
                    key = self._interpret(k)
                    if isinstance(key, Integral):
                        idx: tuple[int, ...] = (int(key),)
                    else:
                        # if key is an array-type, cast to hashable tuple
                        idx = tuple(cast(Iterable[int], key))
                    self._check_index_fits_output(k, idx)
                    key = (sample, *idx, grad_index)

                    # store value for inputs or weights gradients
                    if self._input_gradients:
                        # we compute input gradients first
                        if i < self._num_inputs:
                            input_grad[key] += val
                        else:
                            weights_grad[key] += val
                    else:
                        weights_grad[key] += val

        if self._sparse:
            if self._input_gradients:
                input_grad = input_grad.to_coo()  # pylint: disable=no-member
            weights_grad = weights_grad.to_coo()

        return input_grad, weights_grad

    def _forward(
        self,
        input_data: np.ndarray | None,
        weights: np.ndarray | None,
    ) -> np.ndarray | SparseArray | None:
        """
        Forward pass of the network.
        """
        parameter_values, num_samples = self._preprocess_forward(input_data, weights)

        job = self.sampler.run([(self._circuit, parameter_values[:num_samples])])
        try:
            results = job.result()
        except Exception as exc:
            raise QiskitMachineLearningError(f"Sampler job failed: {exc}") from exc
        result = self._postprocess(num_samples, results)
        return result

    def _backward(
        self,
        input_data: np.ndarray | None,
        weights: np.ndarray | None,
    ) -> tuple[np.ndarray | SparseArray | None, np.ndarray | SparseArray | None]:
        """Backward pass of the network."""
        # prepare parameters in the required format
        parameter_values, num_samples = self._preprocess_forward(input_data, weights)

        input_grad, weights_grad = None, None

        if np.prod(parameter_values.shape) > 0:
            circuits = [self._circuit] * num_samples
            job = None
            if self._input_gradients:
                job = self.gradient.run(circuits, parameter_values)  # type: ignore[arg-type]
            elif len(parameter_values[0]) > self._num_inputs:
                params = [self._circuit.parameters[self._num_inputs :]] * num_samples
                job = self.gradient.run(
                    circuits, parameter_values, parameters=params  # type: ignore[arg-type]
                )

            if job is not None:
                try:
                    results = job.result()
                except Exception as exc:
                    raise QiskitMachineLearningError(f"Sampler job failed: {exc}") from exc

                input_grad, weights_grad = self._postprocess_gradient(num_samples, results)

        return input_grad, weights_grad
