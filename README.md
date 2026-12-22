# Wine quality prediction

Predicts the quality score of a red wine from 11 lab measurements. A random forest behind a Streamlit page with a slider for each measurement.

## Result

| | Accuracy |
|---|---|
| Training data | about 87% |
| Test data | about 61% |

The gap shows that the model overfits. Most wines score 5 or 6, so accuracy alone also hides how it does on rare, very good or very poor wines.

## Run it

```bash
git clone https://github.com/Shubhi-glitch/wine-quality-prediction.git
cd wine-quality-prediction
pip install streamlit scikit-learn joblib numpy
streamlit run app.py
```

If the model does not load, install the scikit-learn version it was saved with.

## Data

[Wine Quality](https://archive.ics.uci.edu/dataset/186/wine+quality) from the UCI Machine Learning Repository: acidity, sugar, chlorides, sulphur dioxide, density, pH, sulphates and alcohol. Scores of 3 to 4 are shown as poor, 5 to 6 as average, 7 to 8 as good.

## Next

- Limit tree depth and use cross-validation to reduce overfitting
- Report recall for each score, not only accuracy
