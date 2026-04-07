import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib
matplotlib.rcParams['font.family'] = 'Malgun Gothic'
matplotlib.rcParams['axes.unicode_minus'] = False
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, accuracy_score

rfm = pd.read_csv('output/rfm_data.csv')

# 학습 변수 설정
features = ['recency', 'frequency', 'avg_gap', 'gap_trend', 'pt_yn_num', 're_register', 'days_to_contract_end']
X = rfm[features].fillna(0)
y = rfm['churn']

# 모델 학습
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
model = RandomForestClassifier(n_estimators=100, random_state=42)
model.fit(X_train, y_train)

# 정확도 출력
y_pred = model.predict(X_test)
acc = accuracy_score(y_test, y_pred)
print(f"✅ 모델 정확도: {acc:.1%}")
print("\n[ 상세 성능 ]")
print(classification_report(y_test, y_pred, target_names=['정상', '이탈위험']))

# 이탈 확률 및 등급 부여
rfm['churn_prob'] = model.predict_proba(X)[:, 1]
rfm['risk'] = pd.cut(rfm['churn_prob'],
                     bins=[0, 0.3, 0.6, 1.0],
                     labels=['Low', 'Mid', 'High'])

# 등급별 회원 수 출력
print("\n[ 이탈 위험 등급 분포 ]")
print(rfm['risk'].value_counts().sort_index())

# 변수 중요도 그래프
importances = pd.Series(model.feature_importances_, index=features).sort_values()
colors = ['#FF4B4B' if v > 0.15 else '#FFA500' if v > 0.08 else '#4CAF50' for v in importances]

plt.figure(figsize=(10, 6))
bars = plt.barh(importances.index, importances.values, color=colors)
plt.title('이탈 예측에 중요한 변수 순위', fontsize=14, fontweight='bold')
plt.xlabel('중요도', fontsize=12)
for bar, val in zip(bars, importances.values):
    plt.text(val + 0.002, bar.get_y() + bar.get_height()/2,
             f'{val:.3f}', va='center', fontsize=10)
plt.tight_layout()
plt.savefig('output/feature_importance.png', dpi=150)
plt.show()

# 결과 저장
rfm.to_csv('output/churn_result.csv', index=False)

# High 위험 회원 목록 출력
high = rfm[rfm['risk'] == 'High'][['member_id','recency','frequency','churn_prob']].sort_values('churn_prob', ascending=False)
print(f"\n🚨 High 위험 회원 ({len(high)}명):")
print(high.head(10).to_string(index=False))
print("\n📁 output/churn_result.csv 저장 완료!")

