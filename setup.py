from pathlib import Path

from setuptools import find_packages, setup

setup(
    packages=find_packages(exclude=["tests*"]),
    install_requires=[
        "transformers==4.38.2",
        "torchvision",
        "datasets",
        "ftfy",
        "tensorboard",
        "Jinja2",
        "omegaconf",
        "wandb",
        "pre-commit",
        "opencv-python",
        "openai",
        "pycocotools",
        "rich",
        "scikit-image",
        "google-generativeai",
        "fschat[model_worker,webui]",
        "langchain",
        "seaborn",
        "beartype",
        "anthropic",
    ],
    python_requires=">=3.10",
)
