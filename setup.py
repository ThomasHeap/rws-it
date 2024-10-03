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
        "torch",
        "transformers",
        "datasets",
        "accelerate",
        "peft",
        "bitsandbytes",
        "wandb",
        "tensorboard",
        "omegaconf>=2.1.0",
        "tqdm>=4.62.0",
        "matplotlib",
        "deepspeed"
    ],
)