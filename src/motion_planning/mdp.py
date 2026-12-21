"""Compatibility imports for motion-planning model architectures.

New code should import from :mod:`motion_planning.architectures`.
"""

from .architectures.common import MarkovDecisionProcess, _batched_action, _basis_at_context
from .architectures.neural_action_lrff import NeuralActionLRFF
from .architectures.neural_action_qrff import NeuralActionQRFF
from .architectures.neural_belief_lrff import NeuralBeliefLRFF
from .architectures.attention_lrff import AttentionBeliefLRFF, PairwiseScoreParameters
