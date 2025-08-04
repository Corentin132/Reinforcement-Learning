# T-AIA (AYAAAAAAAAAAAAAA)

Collection of implementation of reinforcement learning of [gymnasium](https://gymnasium.farama.org/) environments.

## Initializing your python environnment

[Setup a python venv](!https://packaging.python.org/en/latest/guides/installing-using-pip-and-virtual-environments/) and install the required packages:

_Inside the venv_

```sh
python -m pip install -r requirements.txt
```

Every following python commands are expected to be run inside the virtual environment you just created.

## Run an environment

_Inside the venv_

```sh
cd src
python main.py frozen_lake # Set the environment name you want to run
```

## Implementing new environment

When implementing another gymnasium environment, you need to create a new folder inside the [src](/src/) folder named after the environment (see [frozen_lake folder](/src/frozen_lake/) for [Frozen Lake environment](https://gymnasium.farama.org/environments/toy_text/frozen_lake/)).

### Code structure

You can split your code in multiple files inside this folder but the folder **must** have a `main.py` file with this structure:

```py
# This function is mandatory
def main():
    # Your incredible reinforcement leargning code

if __name__ == "__main__":
    main()
```

If you implement common reinforcement learning algorithm (meaning that may be used for another environment) you should write it inside the [common](/src/common) folder.

_Do not forget to export your classes/functions inside the [\_\_init\_\_.py](/src/common/__init__.py)_

### Register your environment

Every environment must be registered in the common [entry point](/src/main.py).

This is done by adding your new environment folder name inside the `choices` list:

```py
# Inside the main function
parser.add_argument(
    "environment",
    type=str,
    help="The environment to use",
    choices=[
        "frozen_lake",
        # Add your new environment folder name here
    ],
)
```

To simplify the debug with VSCode IDE, you should also add it to the `options` list of the `pickEnv` input in the [launch.json](/.vscode/launch.json).
