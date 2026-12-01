from pathlib import Path
import os
import pandas as pd
from EPF.run_storage import configuration, run_id

CWD = Path(__file__).resolve().parent

PIPELINE_START_DATE = pd.to_datetime("2019/01/01")
PIPELINE_END_DATE = pd.to_datetime("2026/07/01")  
FEATURE_SELECTION_START_DATE = pd.to_datetime("2021/07/01")
FEATURE_SELECTION_END_DATE = pd.to_datetime("2023/07/01")  
TRAIN_START = pd.to_datetime("2023/07/01")
TRAIN_END = pd.to_datetime("2025/07/01")  
VALID_START = pd.to_datetime("2025/07/01")  
TEST_START = pd.to_datetime("2026/01/01")  
TARGET_REGION = "nsw"  

FEATURE_SELECTION_SUBSAMPLE_AMOUNT = 30000
FEATURES_UNIQUE_RANKED_LIMIT = 100000000
HORIZON_LENGTH_IN_HOURS = 48
HORIZON_GRANULARITY_IN_MINUTES = 30
FEATURE_GRANULARITY_IN_MINUTES = 30
PRICE_TRANSFORM_SCALE = 100.0
SPIKE_THRESHOLD = 150.0
DIP_THRESHOLD = 0.0
SOURCE_LOOKBACK_DAYS = 400  

RETRY_KNOWN_SOURCE_GAPS = False

SOURCE_DOWNLOADS_ENABLED = False

from EPF.run_storage import apply_saved_configuration
apply_saved_configuration(globals())  

TARGET_REGION = (TARGET_REGION if os.environ.get('EPF_RUN_CONFIG_PATH') else
                 os.environ.get('EPF_PREPARE_REGION', TARGET_REGION)).lower()
ALL_REGIONS = ["nsw", "qld", "vic", "sa"]
if TARGET_REGION not in ALL_REGIONS:
    raise ValueError(f"TARGET_REGION must be one of {ALL_REGIONS}")
if not (PIPELINE_START_DATE <= TRAIN_START < TRAIN_END <= VALID_START
        < TEST_START < PIPELINE_END_DATE
        and PIPELINE_START_DATE <= FEATURE_SELECTION_START_DATE < FEATURE_SELECTION_END_DATE <= VALID_START
        and (FEATURE_SELECTION_END_DATE <= TRAIN_START or TRAIN_END <= FEATURE_SELECTION_START_DATE)):
    raise ValueError("Training and feature selection must be separate, nonempty windows before validation and test; all must fit inside the pipeline dates.")
if (FEATURE_GRANULARITY_IN_MINUTES <= 0 or HORIZON_GRANULARITY_IN_MINUTES <= 0
        or HORIZON_LENGTH_IN_HOURS <= 0
        or HORIZON_GRANULARITY_IN_MINUTES % FEATURE_GRANULARITY_IN_MINUTES
        or HORIZON_LENGTH_IN_HOURS * 60 % HORIZON_GRANULARITY_IN_MINUTES):
    raise ValueError("Forecast and feature intervals must divide the horizon exactly.")
REGION = TARGET_REGION
OTHER_REGIONS = [region for region in ALL_REGIONS if region != TARGET_REGION]
REGION_CITY = {"nsw": "sydney", "qld": "brisbane", "vic": "melbourne", "sa": "adelaide"}
CITY = REGION_CITY[REGION]
ALL_CITIES = list(REGION_CITY.values())
OTHER_CITIES = [city for city in ALL_CITIES if city != CITY]
HORIZON_COUNT = int(HORIZON_LENGTH_IN_HOURS * 60 // HORIZON_GRANULARITY_IN_MINUTES)
PER_HOUR = 60 // FEATURE_GRANULARITY_IN_MINUTES
PER_DAY = 24 * PER_HOUR
PER_WEEK = 7 * PER_DAY
PER_YEAR = int(round(365.25 * PER_DAY))
HALF_HOUR = max(1, 30 // FEATURE_GRANULARITY_IN_MINUTES)
FEATURE_STEPS_PER_HORIZON = HORIZON_GRANULARITY_IN_MINUTES // FEATURE_GRANULARITY_IN_MINUTES
SOURCE_START_DATE = PIPELINE_START_DATE - pd.Timedelta(days=SOURCE_LOOKBACK_DAYS)
SOURCE_END_DATE = PIPELINE_END_DATE + pd.Timedelta(hours=HORIZON_LENGTH_IN_HOURS)
DATA_START_DATE = SOURCE_START_DATE.to_period('M').start_time
DATA_END_DATE = (SOURCE_END_DATE.to_period('M') + 1).start_time

RUN_CONFIG = configuration(globals())
RUN_ID = run_id(RUN_CONFIG)
RUNS_DIR = CWD.parent / 'runs'
RUN_DIR = RUNS_DIR / RUN_ID
PROCESSED_DATA_DIR = CWD / '1_Dataset' / 'Processed_data'
TARGET_DATASET_NAME = '1_dispatch_price.parquet'
TARGET_DATASET_PATH = PROCESSED_DATA_DIR / TARGET_DATASET_NAME
SELECTED_TARGET_COLUMN_NAME = f'{TARGET_REGION}_price'
FEATURE_DATA_DIR = RUN_DIR / 'features'
FEATURE_DATASET_NAME = '0_all_features.parquet'
FEATURES_DATASET_PATH = FEATURE_DATA_DIR / FEATURE_DATASET_NAME
AGG_TARGET_DATASET_PATH = RUN_DIR / 'targets' / 'Targets.parquet'
SELECTED_FEATURES_DIR = RUN_DIR / 'selection'
FEATURES_DATASET_FOR_SELECTION_PATH = SELECTED_FEATURES_DIR / 'FEATURES_DATASET_FOR_SELECTION.parquet'
SELECTION_REPORT_DIR = SELECTED_FEATURES_DIR / 'reports'
FEATURE_IMPORTANCE_HISTORY_PATH = CWD / '4_Features_select' / 'feature_importance_runs.json'
DERIVED_TARGETS_DIR = RUN_DIR / 'model' / '1_derived_targets'
HYPERPARAMETERS_TEMPLATE_PATH = CWD / '5_Model' / 'Data' / '2_hyper_parameters' / 'hyperparameters.json'
HYPERPARAMETERS_PATH = RUN_DIR / 'model' / '2_hyper_parameters' / 'hyperparameters.json'
TRAINED_MODELS_PATH = RUN_DIR / 'model' / '3_trained_models'
HOLISTIC_MODEL_DIR = RUN_DIR / 'model' / '4_combine_models'
VALIDATION_COMPONENT_PREDICTIONS_PATH = HOLISTIC_MODEL_DIR / '1_validation_component_predictions.parquet'
VALIDATION_META_FEATURES_PATH = HOLISTIC_MODEL_DIR / '2_validation_meta_features.parquet'
RESIDUAL_STACKERS_DIR = HOLISTIC_MODEL_DIR / '3_residual_stackers'
RESIDUAL_STACKER_DIAGNOSTICS_PATH = HOLISTIC_MODEL_DIR / '3_residual_stacker_diagnostics.csv'
FINAL_PARAMS_PATH = HOLISTIC_MODEL_DIR / 'final_params.joblib'
VALUE_SIGNAL_MODEL_PATH = HOLISTIC_MODEL_DIR / 'value_signal_model.joblib'
MODEL_RESULTS_DIR = RUN_DIR / 'results'
ANALYSIS_DIR = RUN_DIR / 'analysis'
AEMO_PREDISPATCH_PATH = PROCESSED_DATA_DIR / '6_1_predispatch_price.parquet'
ACTUAL_VS_PREDICTED_TEST_SET = MODEL_RESULTS_DIR / 'actual_vs_predicted_test_set.csv'
NAIVE_FORECASTS_PATH = MODEL_RESULTS_DIR / 'naive_forecasts.parquet'
OPERATING_PROTOCOL_FORECASTS_PATH = MODEL_RESULTS_DIR / 'operating_protocol_forecasts.parquet'

OPTIMIZER_RAW_PRICE_DIR = CWD.parent.parent / '2_Optimizer' / 'optimizer' / '1_Dataset' / '1_Raw_data'

def split_train_validation_test(data):

    from EPF.temporal_validation import available_before
    train = data[(data.index >= TRAIN_START) & available_before(data.index, TRAIN_END, HORIZON_LENGTH_IN_HOURS)]
    validation = data[(data.index >= VALID_START) & available_before(data.index, TEST_START, HORIZON_LENGTH_IN_HOURS)]
    test = data[(data.index >= TEST_START) & (data.index < PIPELINE_END_DATE)]
    return train, validation, test
