import pandas as pd
import os
from sklearn.model_selection import train_test_split
import logging
import yaml

# step 1 creating logs directory if it doesn't exist

log_dir = 'logs'
os.makedirs(log_dir, exist_ok=True) 


# step 2 logging configuration
logger = logging.getLogger('data_ingestion') # logger object creation
logger.setLevel('DEBUG') # setting the level of logging

# step 3 creating handlers
#console handler to see everything in the console and setting level to debug
console_handler = logging.StreamHandler() # introducing console handler via function streamhandler
console_handler.setLevel('DEBUG')


# we create a directory called logs(see log_dirs='logs') and in that we save a file named data ingestion.log
# remember to import os module for this functionality
#and we set the level of file_handler to debug
log_file_path = os.path.join(log_dir, 'data_ingestion.log') 


file_handler = logging.FileHandler(log_file_path)
file_handler.setLevel('DEBUG') 

# STEP 4 SETTING FORMATTERS
# setting the format( a way to see the messages or info) of logging in both console and file handler

formatter = logging.Formatter('%(asctime)s - %(name)s - %(levelname)s - %(message)s')
console_handler.setFormatter(formatter)
file_handler.setFormatter(formatter)


#STEP 5. FINAL STEP
# and finally adding both console and file handler to the logger object
logger.addHandler(console_handler)
logger.addHandler(file_handler)









# FUNCTIONS FOR DATA INGESTION COMPONENT:

def load_params(params_path: str) -> dict:
    """Load parameters from a YAML file."""
    try:
        with open(params_path, 'r') as file:
            params = yaml.safe_load(file)
        logger.debug('Parameters retrieved from %s', params_path)
        return params
    except FileNotFoundError:
        logger.error('File not found: %s', params_path)
        raise
    except yaml.YAMLError as e:
        logger.error('YAML error: %s', e)
        raise
    except Exception as e:
        logger.error('Unexpected error: %s', e)
        raise

def load_data(data_url: str) -> pd.DataFrame: # -> pd.datarframe means it returns dataframe 
    """Load data from a CSV file."""
    try:
        df = pd.read_csv(data_url)
        logger.debug('Data loaded from %s', data_url)
        return df
    except pd.errors.ParserError as e:
        logger.error('Failed to parse the CSV file: %s', e)
        raise
    except Exception as e:
        logger.error('Unexpected error occurred while loading the data: %s', e)
        raise

def preprocess_data(df: pd.DataFrame) -> pd.DataFrame:
    """Preprocess the data."""
    try:
        df.drop(columns = ['Unnamed: 2', 'Unnamed: 3', 'Unnamed: 4'], inplace = True)
        df.rename(columns = {'v1': 'target', 'v2': 'text'}, inplace = True)
        logger.debug('Data preprocessing completed')
        return df
    except KeyError as e:
        logger.error('Missing column in the dataframe: %s', e)
        raise
    except Exception as e:
        logger.error('Unexpected error during preprocessing: %s', e)
        raise

def save_data(train_data: pd.DataFrame, test_data: pd.DataFrame, data_path: str) -> None:
    """Save the train and test datasets."""
    try:
        raw_data_path = os.path.join(data_path, 'raw')
        os.makedirs(raw_data_path, exist_ok=True)
        train_data.to_csv(os.path.join(raw_data_path, "train.csv"), index=False)
        test_data.to_csv(os.path.join(raw_data_path, "test.csv"), index=False)
        logger.debug('Train and test data saved to %s', raw_data_path)
    except Exception as e:
        logger.error('Unexpected error occurred while saving the data: %s', e)
        raise

def main():
    try:
        params = load_params(params_path='ni_params.yaml')
        test_size = params['data_ingestion']['test_size']
        # test_size = 0.2
        data_path = 'https://raw.githubusercontent.com/JohnsonNithin/Datasets/refs/heads/main/spam.csv'
        df = load_data(data_url=data_path)
        final_df = preprocess_data(df)
        train_data, test_data = train_test_split(final_df, test_size=test_size, random_state=2)
        save_data(train_data, test_data, data_path='./data')
    except Exception as e:
        logger.error('Failed to complete the data ingestion process: %s', e)
        print(f"Error: {e}")




if __name__ == '__main__': 
    main()

"""This ensures the script only runs the main() function
when executed directly, not when imported as a module."""
