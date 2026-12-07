# retalix-product-discontinuatio-project
A machine learning project that uses historical product data to predict whether products are likely to be discontinued during the next catalogue range refresh. Developed as part of the Machine Learning in Practice coursework.


## Run locally

From this project directory, install the Python dependencies with `python -m pip install -r requirements.txt`. Place your copies of `ProductDetails.csv` and `CatalogueDiscontinuation.csv` in `data/raw/` and run `notebooks/ml_pipeline.ipynb` to generate the model and evaluation artifacts.

Once the notebook has written `models/deployed_model.json` and the corresponding model file, start the app with `python -m uvicorn app.main:app` and open http://127.0.0.1:8000/.
