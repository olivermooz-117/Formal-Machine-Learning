# Module 10: ML deployment

## Learning outcomes
- Serialise a fitted pipeline
- Serve predictions through a validated API

## Serialisation
Save the whole pipeline so that training and serving preprocess identically.
Only load model files you trust: loading a pickle or joblib file can run code.

## API
    curl -X POST http://127.0.0.1:5000/predict \
      -H "Content-Type: application/json" \
      -d '{"features": [5.1, 3.5, 1.4, 0.2]}'

## Run
    python3 modules/10-ml-deployment/experiment.py
