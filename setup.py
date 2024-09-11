from setuptools import setup


setup(
    name = "rws_it",
    version = "0.0.1",
    keywords = ["test", "xxx"],
    license = "MIT Licence",
    packages=['rws_it'],
    package_dir={'':'src'},
    python_requires='>=3.9.0',
    install_requires=[
        "torch>=1.9.0",
        "transformers>=4.10.0",
        "datasets>=1.11.0",
        "accelerate>=0.5.1",
        "wandb>=0.12.0",
        "tensorboard>=2.6.0",
        "omegaconf>=2.1.0",
        "tqdm>=4.62.0",
        "alpaca-eval"
    ],
)