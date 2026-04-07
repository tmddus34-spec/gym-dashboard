import pandas as pd
import matplotlib.pyplot as plt
import matplotlib
matplotlib.rcParams['font.family'] = 'Malgun Gothic'
matplotlib.rcParams['axes.unicode_minus'] = False

df = pd.read_csv('output/entry_data.csv')
df['entry_time'] = pd.to_datetime(df['entry_time'])

# 시간대별 평균 이용자 수 집계
df['hour'] = df['entry_time'].dt.hour
df['weekday'] = df['entry_time'].dt.day_name()

hourly = df.groupby('hour')['member_id'].count().reset_index()
hourly.columns = ['시간대', '방문수']
hourly['평균'] = (hourly['방문수'] / df['entry_time'].dt.date.nunique()).round(1)

# 혼잡도 등급 나누기
def congestion(x):
    if x >= hourly['평균'].quantile(0.7):
        return '🔴 혼잡'
    elif x >= hourly['평균'].quantile(0.3):
        return '🟡 보통'
    else:
        return '🟢 여유'

hourly['혼잡도'] = hourly['평균'].apply(congestion)

# 그래프 그리기
colors = ['#FF4B4B' if '혼잡' in c else '#FFA500' if '보통' in c else '#4CAF50' 
          for c in hourly['혼잡도']]

plt.figure(figsize=(14, 6))
bars = plt.bar(hourly['시간대'], hourly['평균'], color=colors, edgecolor='white', linewidth=0.5)

for bar, val in zip(bars, hourly['평균']):
    plt.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.1,
             f'{val:.1f}', ha='center', va='bottom', fontsize=9)

plt.title('시간대별 평균 방문자 수 (혼잡도)', fontsize=16, fontweight='bold', pad=15)
plt.xlabel('시간대 (시)', fontsize=12)
plt.ylabel('평균 방문자 수 (명)', fontsize=12)
plt.xticks(hourly['시간대'], [f'{h}시' for h in hourly['시간대']])

from matplotlib.patches import Patch
legend = [Patch(color='#FF4B4B', label='🔴 혼잡'),
          Patch(color='#FFA500', label='🟡 보통'),
          Patch(color='#4CAF50', label='🟢 여유')]
plt.legend(handles=legend, fontsize=11)
plt.tight_layout()
plt.savefig('output/congestion_chart.png', dpi=150)
plt.show()

# 추천 방문 시간 출력
best_times = hourly[hourly['혼잡도'] == '🟢 여유']['시간대'].tolist()
worst_times = hourly[hourly['혼잡도'] == '🔴 혼잡']['시간대'].tolist()

print("✅ STEP 2 완료!")
print(f"\n🟢 추천 방문 시간대: {[str(h)+'시' for h in best_times]}")
print(f"🔴 혼잡 시간대 (피하세요): {[str(h)+'시' for h in worst_times]}")
print("\n📁 output/congestion_chart.png 저장 완료!")
