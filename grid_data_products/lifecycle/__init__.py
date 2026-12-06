"""Customer Lifecycle Models layer for the grid data-products platform.

A retail-energy customer lifecycle layer built on the platform's
lakehouse discipline: a frozen synthetic customer dataset published as
a versioned gold data product, churn and propensity models developed
with validation-only selection and honest baselines, an MLflow model
registry on a local file store, batch scoring packaged as a
serving-shaped artifact behind the platform's FastAPI service, a drift
monitoring report, and a retention-offer A/B worked example.

The operating form is Spark + MLflow + a model registry - the shape of
a managed lakehouse ML workflow - implemented locally. Nothing here
runs on, or claims to be, a managed cloud platform.
"""

LAYER_VERSION = "1.0.0"

MODEL_NAMES = {"churned": "lifecycle-churn-model",
               "upgrade": "lifecycle-propensity-model"}
EXPERIMENTS = {"churned": "grid-lifecycle-churn",
               "upgrade": "grid-lifecycle-propensity"}
