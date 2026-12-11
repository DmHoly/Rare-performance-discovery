"""Local Streamlit playground. Run: streamlit run app.py."""
import pandas as pd
import streamlit as st
from rpd import synthetic,FEATURES,apply_rule
from discovery import analyze
from optics import optical_population
from adaptive import adaptive_is

st.set_page_config(page_title="Rare Performance Discovery",layout="wide")
st.title("Rare Performance Discovery")
st.caption("Explore exceptional device populations; associations are not causal mechanisms.")
mode=st.sidebar.selectbox("Dataset",["Synthetic mechanisms","Optical thin film","CSV"])
if mode=="CSV":
    upload=st.sidebar.file_uploader("CSV",type=["csv"])
    if upload is None: st.stop()
    try: df=pd.read_csv(upload)
    except Exception as exc: st.error(str(exc)); st.stop()
    if df.empty: st.error("Empty dataset"); st.stop()
    numeric=df.select_dtypes("number").columns.tolist()
    if not numeric: st.error("At least one numeric target is needed"); st.stop()
    target=st.sidebar.selectbox("Performance",numeric)
    group=st.sidebar.selectbox("Independent group",list(df.columns))
    options=[c for c in numeric if c not in (target,group) and not c.startswith("truth_")]
    features=st.sidebar.multiselect("Predictors (exclude IDs and target-derived columns)",options,default=[])
else:
    @st.cache_data
    def demo(mode):
        return synthetic() if mode=="Synthetic mechanisms" else optical_population()
    df=demo(mode); group="wafer"
    target="eqe" if mode=="Synthetic mechanisms" else "transmission"
    features=FEATURES if mode=="Synthetic mechanisms" else ["index","thickness_nm","noise"]
direction=st.sidebar.radio("Tail",["high","low"])
q=st.sidebar.slider("Tail quantile",.90,.999,.99,.001)
depth=st.sidebar.slider("Maximum predicates",1,3,2)
support=st.sidebar.number_input("Minimum discovery support",min_value=10,value=100)
st.write(f"{len(df):,} devices · {df[group].nunique()} groups")
st.bar_chart(df[target].value_counts(bins=40,sort=False).rename("count").set_axis([str(x) for x in df[target].value_counts(bins=40,sort=False).index]))
if len(features)>12 or len(df)>100000:
    st.warning("Playground limit: 12 predictors and 100,000 rows. Use Python for larger analyses."); st.stop()
if st.button("Discover and validate"):
    try:
        result=analyze(df,features,target,group,quantile=q,depth=depth,support=int(support),direction=direction)
    except (ValueError,TypeError) as exc: st.error(str(exc)); st.stop()
    a,b,c=st.columns(3)
    a.metric("Frozen threshold",f"{result['threshold']:.5g}")
    b.metric("Validation prevalence",f"{result['test_prevalence']:.2%}")
    c.metric("Held-out groups",result["test_groups"])
    report=result["report"]
    st.dataframe(report,use_container_width=True)
    st.caption("Cluster bootstrap intervals are exploratory, not simultaneous confidence bounds; few groups or rare hits can make them unreliable.")
    if not report.empty:
        st.bar_chart(report.set_index("rule")[["lift","within_group_lift"]])
        st.download_button("Download report",report.to_csv(index=False),"rpd_report.csv","text/csv")
        hold=result["test"]; mask=apply_rule(hold,result["rules"][0])
        st.subheader("Top discovery rule: held-out population")
        st.scatter_chart(hold.assign(rule=mask.astype(str)),x=features[0],y=target,color="rule")
if mode=="Optical thin film":
    st.divider()
    st.subheader("Simulator-only adaptive importance sampling")
    st.caption("Nominal Gaussian manufacturing law; event T < 0.85; independent pilot and evaluation samples.")
    if st.button("Compare Monte Carlo and importance sampling"):
        st.json(adaptive_is())
