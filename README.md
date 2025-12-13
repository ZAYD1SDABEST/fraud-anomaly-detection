This is the reviews portion of our project, where the reviews of products are determined to be fraud or not. We test different models to see which model we should implement. For the dataset, Amazon Product Review ( Spam and Non Spam) kaggle dataset by Naveed Husain, which the entire dataset was moved to here, and is located in thedirectory called archive. This program needs to be ran on High Performance computing, which we used this school's.

To run this program, please first create this virtual environment using the command "python3 -m venv "$HOME/venvs/review-fraud-env"", and then start it using this command "source "$HOME/venvs/review-fraud-env/bin/activate"". The python version that we are using is 3.9.18. All of the libraries need to be installed by running the command "pip install -r requirements.txt". 

After activating the virtual environment, please enter "sbatch ReviewModelEvaluator.sh". This will run our program, which is the ReviewModelEvaluator.py. It cleans and preprocesses the text using the TF-IDF, and uses equal amounts of fraud and not fraud reviews. 

The outputs will be shown using the command "tail -f ReviewsModelEvaluator.out", where ReviewsModelEvaluator.out shows the outputs of the program being run. To see any of the errors, enter the command "tail -f ReviewsModelEvaluator.err", where all the errors will keep on listing. If the file is empty, it indicates that there are no errors. There will be warning s in regards to model evaluations, which you can ignore.

The models that we evaluate are xgboost, random forest classifier, and linear regression, alll with no oversampling technique, SMOTE, and Random Oversampler. This will immediately output models as a pt file for each of them with no oversampling technique, SMOTE, and Random Oversampler.

We then export the best model out of this hpc and into our backend, where it will be used for live evaluation of product reviews.

Citing the dataset:
Naveed Hussain, Hamid Turab Mirza, Ibrar Hussain, Faiza Iqbal, and Imran Memon, “Spam Review Detection using the Linguistic and Spammer Behavioral Methods,” IEEE Access (2020), United States, pp: 53801-53816, Vol: 8, Standard: 2169-3536.

