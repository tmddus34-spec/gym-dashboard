import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib
matplotlib.rcParams['font.family'] = 'Malgun Gothic'
matplotlib.rcParams['axes.unicode_minus'] = False

rfm = pd.read_csv('output/churn_result.csv')
np.random.seed(42)

# 등급별 기본 이탈 확률 설정
risk_prob = {'High': 0.75, 'Mid': 0.40, 'Low': 0.15}
# 개입 시 이탈 확률 감소율
intervention_effect = {'High': 0.35, 'Mid': 0.20, 'Low': 0.05}

N_SIM = 1000  # 시뮬레이션 반복 횟수

print("=" * 50)
print("     🔬 몬테카를로 시뮬레이션 검증 (1000회)")
print("=" * 50)

before_list = []
after_list = []

for _ in range(N_SIM):
    before_churn = 0
    after_churn = 0
    for _, row in rfm.iterrows():
        grade = str(row['risk'])
        if grade not in risk_prob:
            continue
        prob_before = risk_prob[grade]
        prob_after = prob_before * (1 - intervention_effect[grade])

        if np.random.random() < prob_before:
            before_churn += 1
        if np.random.random() < prob_after:
            after_churn += 1

    before_list.append(before_churn / len(rfm))
    after_list.append(after_churn / len(rfm))

before_mean = np.mean(before_list)
after_mean  = np.mean(after_list)
before_std  = np.std(before_list)
after_std   = np.std(after_list)
reduction   = before_mean - after_mean

print(f"\n개입 전 평균 이탈률: {before_mean:.1%} (±{before_std:.1%})")
print(f"개입 후 평균 이탈률: {after_mean:.1%} (±{after_std:.1%})")
print(f"이탈 감소 효과:      {reduction:.1%}")
print(f"유지된 회원 수 (평균): {reduction * len(rfm):.1f}명")

# 시각화
fig, axes = plt.subplots(1, 2, figsize=(14, 5))

# 히스토그램
axes[0].hist(before_list, bins=30, alpha=0.6, color='#FF6B6B', label=f'개입 전 ({before_mean:.1%})')
axes[0].hist(after_list,  bins=30, alpha=0.6, color='#4CAF50', label=f'개입 후 ({after_mean:.1%})')
axes[0].axvline(before_mean, color='#CC0000', linestyle='--', linewidth=2)
axes[0].axvline(after_mean,  color='#2E7D32', linestyle='--', linewidth=2)
axes[0].set_title('이탈률 분포 비교 (1000회 시뮬레이션)', fontsize=13, fontweight='bold')
axes[0].set_xlabel('이탈률', fontsize=11)
axes[0].set_ylabel('빈도', fontsize=11)
axes[0].legend(fontsize=11)

# 막대 그래프
categories = ['개입 전', '개입 후']
means = [before_mean * 100, after_mean * 100]
stds  = [before_std * 100,  after_std * 100]
colors = ['#FF6B6B', '#4CAF50']

bars = axes[1].bar(categories, means, yerr=stds, color=colors,
                   capsize=8, edgecolor='white', linewidth=0.5, width=0.4)
for bar, val in zip(bars, means):
    axes[1].text(bar.get_x()+bar.get_width()/2, bar.get_height()+1,
                 f'{val:.1f}%', ha='center', va='bottom',
                 fontsize=13, fontweight='bold')

axes[1].set_title('개입 전후 평균 이탈률 비교', fontsize=13, fontweight='bold')
axes[1].set_ylabel('이탈률 (%)', fontsize=11)
axes[1].set_ylim(0, max(means) * 1.3)
plt.tight_layout()
plt.savefig('output/simulation_result.png', dpi=150)
plt.show()

# 결과 저장
sim_df = pd.DataFrame({'개입전_이탈률': before_list, '개입후_이탈률': after_list})
sim_df.to_csv('output/simulation_data.csv', index=False)

print("\n✅ STEP 5 완료!")
print("📁 output/simulation_result.png 저장 완료!")

