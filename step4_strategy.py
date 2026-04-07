import os
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
matplotlib.rcParams['font.family'] = 'Malgun Gothic'
matplotlib.rcParams['axes.unicode_minus'] = False

BASE = os.path.dirname(os.path.abspath(__file__))
OUTPUT = os.path.join(BASE, 'output')
os.makedirs(OUTPUT, exist_ok=True)

rfm = pd.read_csv(os.path.join(OUTPUT, 'churn_result.csv'))

strategy_map = {
    'High': {'action': '쿠폰 발송 + 트레이너 1:1 연락', 'cost': 5000, 'retention_rate': 0.35},
    'Mid':  {'action': '앱 푸시 알림 + 이벤트 안내',    'cost': 500,  'retention_rate': 0.20},
    'Low':  {'action': '월 1회 만족도 조사',             'cost': 100,  'retention_rate': 0.05},
}

monthly_fee = 60000

print("=" * 55)
print("        📋 등급별 운영 전략 및 비용편익 분석")
print("=" * 55)

total_cost = 0
total_revenue = 0
results = []

for grade, info in strategy_map.items():
    members = rfm[rfm['risk'] == grade]
    n = len(members)
    cost = n * info['cost']
    saved = int(n * info['retention_rate'])
    revenue = saved * monthly_fee
    roi = ((revenue - cost) / cost * 100) if cost > 0 else 0

    total_cost += cost
    total_revenue += revenue
    results.append({
        '등급': grade,
        '회원수': n,
        '대응전략': info['action'],
        '개입비용': f"{cost:,}원",
        '유지예상': f"{saved}명",
        '기대수익': f"{revenue:,}원",
        'ROI': f"{roi:.0f}%"
    })

    print(f"\n🎯 [{grade}] 위험 등급 — {n}명")
    print(f"   전략: {info['action']}")
    print(f"   비용: {cost:,}원 | 유지 예상: {saved}명 | 기대수익: {revenue:,}원 | ROI: {roi:.0f}%")

print("\n" + "=" * 55)
total_roi = ((total_revenue - total_cost) / total_cost * 100) if total_cost > 0 else 0
print(f"💰 총 개입 비용:  {total_cost:,}원")
print(f"📈 총 기대 수익:  {total_revenue:,}원")
print(f"🏆 전체 ROI:      {total_roi:.0f}%")
print("=" * 55)

result_df = pd.DataFrame(results)
result_df.to_csv(os.path.join(OUTPUT, 'strategy_result.csv'), index=False, encoding='utf-8-sig')

grades = ['High', 'Mid', 'Low']
costs    = [len(rfm[rfm['risk']==g]) * strategy_map[g]['cost'] for g in grades]
revenues = [int(len(rfm[rfm['risk']==g]) * strategy_map[g]['retention_rate']) * monthly_fee for g in grades]

x = range(len(grades))
width = 0.35

fig, ax = plt.subplots(figsize=(10, 6))
b1 = ax.bar([i - width/2 for i in x], costs,    width, label='개입 비용', color='#FF6B6B')
b2 = ax.bar([i + width/2 for i in x], revenues, width, label='기대 수익', color='#4CAF50')

for bar in b1:
    ax.text(bar.get_x()+bar.get_width()/2, bar.get_height()+200,
            f'{int(bar.get_height()):,}원', ha='center', va='bottom', fontsize=9)
for bar in b2:
    ax.text(bar.get_x()+bar.get_width()/2, bar.get_height()+200,
            f'{int(bar.get_height()):,}원', ha='center', va='bottom', fontsize=9)

ax.set_title('등급별 개입 비용 vs 기대 수익', fontsize=14, fontweight='bold')
ax.set_xticks(list(x))
ax.set_xticklabels(['High 위험', 'Mid 위험', 'Low 위험'], fontsize=12)
ax.set_ylabel('금액 (원)', fontsize=12)
ax.legend(fontsize=11)
plt.tight_layout()

save_path = os.path.join(OUTPUT, 'strategy_chart.png')
plt.savefig(save_path, dpi=150)
plt.close()

print(f"\n✅ STEP 4 완료!")
print(f"📁 저장 경로: {save_path}")
