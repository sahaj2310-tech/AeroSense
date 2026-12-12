# Models of the original application (legacy)

The files in this folder are the models used by the original dashboard (`src/dashboard.py`) and written by
`src/train_model.py`: an XGBoost classifier of the firmware's seven classes, an LSTM forecaster, and their
encoder and scaler. They are kept unchanged as a record.

They were trained on all 24,269 rows of `data/Sensor_Dataset.csv`, including the 16,237 oversampled rows, with
stratified random splits, and their targets are labels computed from the input columns. Their reported test
accuracy (about 98%) therefore does not measure performance on new data. They were not used in the re-analysis.

The int8 network that was evaluated and benchmarked on the ESP32-S3 is
[`reanalysis/results/mlp_int8.tflite`](../reanalysis/results/mlp_int8.tflite).
