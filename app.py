from flask import Flask, request, jsonify
import numpy as np
import joblib
import pandas as pd

app = Flask(__name__)

# ==============================================
# 모델 및 feature list 로드
# ==============================================
MODEL_PATH = "model/lightgbm_huber_tuned_v2.pkl"
FEATURE_PATH = "model/feature_list.pkl"

print(" 모델 로딩 중...")
model = joblib.load(MODEL_PATH)
feature_list = joblib.load(FEATURE_PATH)
print(f" 모델 로드 완료! ({len(feature_list)}개 feature)")

# ==============================================
# 예측 엔드포인트 정의
# ==============================================
@app.route("/predict", methods=["POST"])
def predict():
    try:
        data = request.get_json()
        features = np.array(data["features"]).reshape(1, -1)

        # 입력 feature 개수 검증
        if features.shape[1] != len(feature_list):
            return jsonify({
                "error": f"입력 feature 개수({features.shape[1]})가 모델 요구사항({len(feature_list)})과 다릅니다."
            }), 400

        # DataFrame으로 변환 (feature 이름 일치)
        df = pd.DataFrame(features, columns=feature_list)

        # 예측 (Huber 모델은 log1p(y) 기반 학습)
        y_pred_log = model.predict(df)

        # log → 실제값(원 단위) 복원
        predicted_cost = float(np.expm1(y_pred_log[0]))
        predicted_cost = np.clip(predicted_cost, 0, None)  # 음수 방지

        return jsonify({
            "predicted_total_cost": round(predicted_cost, 2),
            "unit": "KRW",
            "feature_count": len(feature_list)
        })

    except Exception as e:
        return jsonify({"error": str(e)}), 500

# ==============================================
# 서버 실행
# ==============================================
if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000, debug=True)