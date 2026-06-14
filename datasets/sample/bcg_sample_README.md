# Sample BCG Dataset

This directory contains sample Ballistocardiography (BCG) data for testing the smart sleep processing pipeline.

## Format
CSV files with columns:
- `timestamp_ms` — milliseconds since recording start
- `piezo_raw` — raw piezoelectric sensor value (mV)
- `temp_c` — mattress surface temperature
- `label` — sleep stage ground truth (for supervised evaluation)

## Generating Sample Data
```python
python src/smart_sleep/utils/generate_sample_data.py --duration 3600 --output datasets/sample/
```
