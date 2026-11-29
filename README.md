# AgriScope

AgriScope is a local crop-intelligence application for Andhra Pradesh. It combines historical Kaggle-only crop records, exact prior-yield lag forecasts, contextual field and satellite views, and model backtest reporting.

## Run the backend

```powershell
Set-Location C:\AgriScope\backend
python -m pip install -r requirements.txt
python -m uvicorn main:app --host 127.0.0.1 --port 8000
```

## Run the frontend

```powershell
Set-Location C:\AgriScope\frontend
npm install
npm run dev -- --host 127.0.0.1 --port 5173
```

Open `http://127.0.0.1:5173`.

## Model honesty

The deployed forecasts use exact prior-yield lags only. Rice uses Ridge alpha=10, trained at request time from all 13 historical Andhra Pradesh Rice districts, while user-facing Rice prediction choices remain limited to East Godavari, Guntur, Krishna, and Kurnool. Dry chillies uses its separate crop model.

- `yield_lag1`
- `yield_lag2`
- `yield_roll3`

The source is Kaggle crop production coverage for 1997-2014. Satellite and soil values are contextual only and are not model inputs to these deployed models. Rice's R² of 0.752 is the statewide 13-district 2011-2014 backtest (104 rows); on only the four served districts, the same statewide-trained model scores R² 0.477 (32 rows). All metrics are historical pre-season forecast backtests and do not guarantee future accuracy.
