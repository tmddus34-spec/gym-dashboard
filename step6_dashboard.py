import os
import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib
from PIL import Image
matplotlib.rcParams['font.family'] = 'Malgun Gothic'
matplotlib.rcParams['axes.unicode_minus'] = False

BASE = os.path.dirname(os.path.abspath(__file__))

st.set_page_config(page_title="헬스장 운영 대시보드", page_icon="🏋️", layout="wide")
st.title("🏋️ 헬스장 운영 관리 대시보드")

rfm   = pd.read_csv(os.path.join(BASE, 'output', 'churn_result.csv'))
entry = pd.read_csv(os.path.join(BASE, 'output', 'entry_data.csv'))
strat = pd.read_csv(os.path.join(BASE, 'output', 'strategy_result.csv'))
entry['entry_time'] = pd.to_datetime(entry['entry_time'])

st.markdown("---")
col1, col2, col3, col4 = st.columns(4)
col1.metric("👥 전체 회원",      f"{len(rfm)}명")
col2.metric("🚨 High 위험 회원", f"{len(rfm[rfm['risk']=='High'])}명")
col3.metric("⚠️ Mid 위험 회원",  f"{len(rfm[rfm['risk']=='Mid'])}명")
col4.metric("✅ Low 안전 회원",  f"{len(rfm[rfm['risk']=='Low'])}명")
st.markdown("---")

tab1, tab2, tab3 = st.tabs(["📊 혼잡도 분석", "🚨 이탈 위험 관리", "💰 운영 전략"])

with tab1:
    st.subheader("시간대별 평균 방문자 수")
    entry['hour'] = entry['entry_time'].dt.hour
    hourly = entry.groupby('hour')['member_id'].count().reset_index()
    hourly.columns = ['시간대', '방문수']
    days = entry['entry_time'].dt.date.nunique()
    hourly['평균'] = (hourly['방문수'] / days).round(1)

    def congestion(x):
        if x >= hourly['평균'].quantile(0.7): return '🔴 혼잡'
        elif x >= hourly['평균'].quantile(0.3): return '🟡 보통'
        else: return '🟢 여유'
    hourly['혼잡도'] = hourly['평균'].apply(congestion)

    colors = ['#FF4B4B' if '혼잡' in c else '#FFA500' if '보통' in c else '#4CAF50'
              for c in hourly['혼잡도']]
    fig, ax = plt.subplots(figsize=(12, 4))
    ax.bar(hourly['시간대'], hourly['평균'], color=colors)
    ax.set_title('시간대별 평균 방문자 수', fontsize=13, fontweight='bold')
    ax.set_xlabel('시간대')
    ax.set_ylabel('평균 방문자 수')
    ax.set_xticks(hourly['시간대'])
    ax.set_xticklabels([f'{h}시' for h in hourly['시간대']])
    st.pyplot(fig)

    best  = hourly[hourly['혼잡도'] == '🟢 여유']['시간대'].tolist()
    worst = hourly[hourly['혼잡도'] == '🔴 혼잡']['시간대'].tolist()
    st.success(f"✅ 추천 방문 시간: {[str(h)+'시' for h in best]}")
    st.error(f"🔴 혼잡 시간대 (피하세요): {[str(h)+'시' for h in worst]}")

with tab2:
    st.subheader("이탈 위험 회원 목록")
    grade = st.selectbox("위험 등급 선택", ['전체', 'High', 'Mid', 'Low'])
    filtered = rfm if grade == '전체' else rfm[rfm['risk'] == grade]
    show = filtered[['member_id','recency','frequency','avg_gap','churn_prob','risk']].copy()
    show.columns = ['회원ID','마지막방문(일전)','총방문수','평균방문간격','이탈확률','위험등급']
    show['이탈확률'] = show['이탈확률'].apply(lambda x: f"{x:.1%}")
    st.dataframe(show.sort_values('이탈확률', ascending=False), use_container_width=True)
    st.info(f"총 {len(filtered)}명 표시 중")

with tab3:
    st.subheader("등급별 운영 전략 및 비용편익")
    st.dataframe(strat, use_container_width=True)

    st.markdown("---")
    st.subheader("📈 비용 vs 기대수익 차트")
    img1 = Image.open(os.path.join(BASE, 'output', 'strategy_chart.png'))
    st.image(img1, use_column_width=True)

    st.markdown("---")
    st.subheader("🔬 시뮬레이션 검증 결과")
    img2 = Image.open(os.path.join(BASE, 'output', 'simulation_result.png'))
    st.image(img2, use_column_width=True)
