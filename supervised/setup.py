from setuptools import setup, find_packages

setup(
    name="trainer",
    version="0.2.0",
    packages=find_packages(),
    install_requires=[
        "numpy",
        "db-dtypes",
        "google-cloud-bigquery",
        "google-cloud-bigquery-storage",
        "google-cloud-storage",
        "pandas",
        "pyarrow",
        "scikit-learn>=1.5,<1.6",
        "xgboost>=2.1,<2.2",
        "matplotlib",
        "joblib",
    ],
)
