"""
插值实验项目 - 源代码包
"""

from .math_utils import MathUtils, Matrix, LinearSolver, NumericalDiff
from .interpolation import (
    VandermondeInterpolation,
    LagrangeInterpolation,
    NewtonInterpolation,
    NewtonDividedDifferenceInterpolation,
    PiecewiseLinearInterpolation,
    PiecewiseCubicHermiteInterpolation,
    create_interpolation
)
from .utils import (
    TargetFunction,
    Sampler,
    ErrorAnalyzer,
    InterpolationTester,
    InterpolationRemainder
)
from .data_export import DataExporter

__all__ = [
    # Math utilities
    'MathUtils',
    'Matrix',
    'LinearSolver',
    'NumericalDiff',
    
    # Interpolation methods
    'VandermondeInterpolation',
    'LagrangeInterpolation',
    'NewtonInterpolation',
    'NewtonDividedDifferenceInterpolation',
    'PiecewiseLinearInterpolation',
    'PiecewiseCubicHermiteInterpolation',
    'create_interpolation',
    
    # Utilities
    'TargetFunction',
    'Sampler',
    'ErrorAnalyzer',
    'InterpolationTester',
    'InterpolationRemainder',
    'DataExporter',
]

