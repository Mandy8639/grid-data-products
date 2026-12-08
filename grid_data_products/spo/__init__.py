"""SPO analytics layer - System Planning & Operations shaped ML.

Feeder-load forecasting and transformer failure-risk models with an
experiment log and a gated registry, a simulated AMI stream with
exactly-once effect and late-record restatement, and an automated
reporting pack with a deterministic ranked intervention list.

Synthetic data throughout; the stream is an in-process simulation
(no Kafka); models are scikit-learn. See README's Extension 3 note.
"""

from . import build, data, models, registry, reporting, serving, streaming  # noqa: F401
