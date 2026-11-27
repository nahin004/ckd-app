# Kidney health checker (CKD project app)

Two tabs:
1. **Clinical data** -> XGBoost model (`models/best_ckd_xgb_pipeline.pkl`)
2. **CT image** -> EfficientNet-B0 + Grad-CAM (`models/kidney_ct_efficientnet_b0.pt`)

## Folder
```
ckd_app/
├── app.py
├── requirements.txt
└── models/
    ├── best_ckd_xgb_pipeline.pkl
    └── kidney_ct_efficientnet_b0.pt
```

## Run in Google Colab (no install on your PC)
Cell 1 - upload ckd_app.zip and the 2 model files:
```python
from google.colab import files
files.upload()            # choose ckd_app.zip, best_ckd_xgb_pipeline.pkl, kidney_ct_efficientnet_b0.pt
!unzip -o -q ckd_app.zip
!mv *.pkl *.pt ckd_app/models/
!pip install -q streamlit      # Colab already has torch, scikit-learn and xgboost
```
Cell 2 - start the app and get a public link:
```python
!wget -q -nc https://github.com/cloudflare/cloudflared/releases/latest/download/cloudflared-linux-amd64 -O cloudflared && chmod +x cloudflared
!pkill -f cloudflared; pkill -f streamlit; sleep 2
!nohup streamlit run ckd_app/app.py --server.port 8501 --server.headless true > st.log 2>&1 &
!sleep 8 && curl -s localhost:8501/_stcore/health && echo "  <- app is running"
!nohup ./cloudflared tunnel --url http://localhost:8501 > cf.log 2>&1 &
!sleep 15 && grep -o "https://[a-z0-9-]*\.trycloudflare\.com" cf.log | head -1
```
Open the https://....trycloudflare.com link. If it shows "Error 1033", wait 30 seconds and refresh.
The link works while this Colab notebook stays open. Problems? Run `!cat st.log` (app) or `!cat cf.log` (tunnel).

## Run on your own PC
```
pip install -r requirements.txt
streamlit run app.py
```
The app opens at http://localhost:8501

## Note
Research and education project. Not a medical diagnosis.
