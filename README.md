# Instruction Tuning Framework


## Installation

1. Clone the repository:
   ```
   git clone https://github.com/ThomasHeap/rws-it.git
   cd rws-it
   ```

2. Install the package:
   ```
   pip install -e .
   ```

## Usage

1. Prepare your configuration file. You can use one of the provided method-specific configs (`configs/rws_it.yaml`, `configs/dpo.yaml`, `configs/rebel.yaml`) or create your own based on `configs/base_config.yaml`.

2. Run the training script:
   ```
   train-instruction configs/rws_it_config.yaml
   ```

   Replace `rws_it.yaml` with the appropriate config file for your chosen method.

3. Monitor training progress:
   - If using Weights & Biases, you can view the progress in your W&B dashboard.
   - If using TensorBoard, run `tensorboard --logdir=logs/tensorboard` and open the provided URL in your browser.

