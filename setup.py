"""Setup configuration for asr-evalkit."""

from setuptools import setup, find_packages

with open("README.md", encoding="utf-8") as f:
    long_description = f.read()

with open("requirements.txt", encoding="utf-8") as f:
    requirements = [
        line.strip()
        for line in f
        if line.strip() and not line.startswith("#")
    ]

setup(
    name="asr_evalkit",
    version="0.1.0",
    description=(
        "ASR Model Evaluation Toolkit — Evaluate speech recognition models "
        "with modular metrics, normalizers, and datasets"
    ),
    long_description=long_description,
    long_description_content_type="text/markdown",
    author="Quy-Anh Dang",
    license="MIT",
    python_requires=">=3.10",
    packages=find_packages(include=["asr_evalkit*"]),
    install_requires=requirements,
    extras_require={
        "nemo": ["nemo_toolkit[asr]>=1.20.0"],
        "dev": ["pytest>=7.0.0", "pytest-cov>=4.0.0"],
    },
    entry_points={
        "console_scripts": [
            "asr-evalkit=asr_evalkit.cli:main",
        ],
    },
    keywords=["asr", "speech-recognition", "evaluation", "wer", "cer", "whisper", "nemo"],
    classifiers=[
        "Development Status :: 4 - Beta",
        "Intended Audience :: Developers",
        "Intended Audience :: Science/Research",
        "License :: OSI Approved :: MIT License",
        "Programming Language :: Python :: 3",
        "Programming Language :: Python :: 3.10",
        "Programming Language :: Python :: 3.11",
        "Programming Language :: Python :: 3.12",
        "Topic :: Scientific/Engineering :: Artificial Intelligence",
    ],
    project_urls={
        "Homepage": "https://github.com/knoveleng/asr-evalkit",
        "Documentation": "https://github.com/knoveleng/asr-evalkit/tree/main/docs",
        "Repository": "https://github.com/knoveleng/asr-evalkit",
    },
)
