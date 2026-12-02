"""grid_data_products - a Databricks-style data-products platform.

Medallion lakehouse (bronze/silver/gold) over synthetic utility grid
data, governed data products with data contracts and quality gates, a
Unity-Catalog-shaped registry with role-based access, a FastAPI service
and an AI data-quality triage assistant with a frozen eval.
"""

__all__ = ["generate", "lakehouse", "contracts", "catalog", "pipeline", "triage"]
