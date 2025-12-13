This is the images portion of the project, where we train on matching the images and the titles of the products together. This can only be run on a high performance computing system, in which we used the school's.

To down load the dataset, please go to this link https://amazon-berkeley-objects.s3.amazonaws.com/index.html
To start this, please create the virtual environment using the command "python3 -m venv "$HOME/venvs/abo-py310"", then start it using "source "$HOME/venvs/abo-py310/bin/activate"". Once activating this, make sure the python version is 3.10.18.

Plese install all of the requirements by running "pip install -r requirements.txt".

Training and testing all occurs when you enter the command "sbatch finalized_CLIP_trainer_evaluator.sh". To view the output, please run the command "tail -f finalized_CLIP_trainer_evaluator_output.txt", and to view the error log, please enter the command "tail -f finalized_CLIP_trainer_evaluator_error.txt".

This will take a very long time for training, potentially days, so this is why I suggest to use the HPC. 

The models will be saved under the directory run_2k, where the best model best.pt will be stored. This program will generate a pt for each epoch, and save the best epoch as best.pt, but for submission purposes, I will only keep best.pt here.

The dataset that we use is the https://amazon-berkeley-objects.s3.amazonaws.com/index.html, you do not need to download it. It is already here.
