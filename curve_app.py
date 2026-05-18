import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import math
from io import BytesIO

# 设置页面配置
st.set_page_config(page_title="标准曲线计算器", layout="wide")
st.title("📈 标准曲线计算器")

# 初始化 session_state
if "data" not in st.session_state:
    st.session_state.data = pd.DataFrame(columns=["浓度 (mg/L)", "吸光度"])
if "fit_params" not in st.session_state:
    st.session_state.fit_params = None

# ----------------------------- 拟合函数 -----------------------------
def quadratic_fit(conc, abs_val):
    if len(conc) < 3:
        raise Exception("二次拟合至少需要3个数据点")
    a, b, c = np.polyfit(conc, abs_val, 2)
    pred = a*conc**2 + b*conc + c
    ss_res = np.sum((abs_val - pred)**2)
    ss_tot = np.sum((abs_val - np.mean(abs_val))**2)
    r2 = 1 - ss_res/ss_tot if ss_tot != 0 else 0
    return a, b, c, r2

def linear_fit(conc, abs_val):
    if len(conc) < 2:
        raise Exception("线性拟合至少需要2个数据点")
    if np.std(conc) == 0:
        raise Exception("浓度值全部相同，无法拟合")
    slope, intercept = np.polyfit(conc, abs_val, 1)
    pred = slope*conc + intercept
    ss_res = np.sum((abs_val - pred)**2)
    ss_tot = np.sum((abs_val - np.mean(abs_val))**2)
    r2 = 1 - ss_res/ss_tot if ss_tot != 0 else 0
    return slope, intercept, r2

def conc_from_abs_quadratic(a, b, c, abs_val):
    delta = b**2 - 4*a*(c - abs_val)
    if delta < 0:
        return None
    sqrt_delta = np.sqrt(delta)
    c1 = (-b + sqrt_delta)/(2*a)
    c2 = (-b - sqrt_delta)/(2*a)
    valid = [x for x in (c1, c2) if x >= 0]
    return min(valid) if valid else None

def conc_from_abs_linear(slope, intercept, abs_val):
    if slope == 0:
        return None
    conc = (abs_val - intercept)/slope
    return conc if conc >= 0 else None

def abs_from_conc_quadratic(a, b, c, conc):
    return a*conc**2 + b*conc + c

def abs_from_conc_linear(slope, intercept, conc):
    return slope*conc + intercept

# ----------------------------- 侧边栏 -----------------------------
st.sidebar.header("⚙️ 拟合设置")
fit_type = st.sidebar.radio("拟合类型", options=["二次拟合", "线性拟合"], index=0)
fit_type_key = "quadratic" if fit_type == "二次拟合" else "linear"

st.sidebar.header("📁 数据导入")
uploaded_file = st.sidebar.file_uploader("上传 Excel 文件 (.xlsx, .xls)", type=["xlsx", "xls"])
if uploaded_file is not None:
    try:
        df_excel = pd.read_excel(uploaded_file, header=0)
        conc_col = df_excel.columns[0]
        abs_col = df_excel.columns[1]
        new_df = pd.DataFrame({
            "浓度 (mg/L)": pd.to_numeric(df_excel[conc_col], errors='coerce'),
            "吸光度": pd.to_numeric(df_excel[abs_col], errors='coerce')
        }).dropna()
        if not new_df.empty:
            st.session_state.data = new_df
            st.sidebar.success(f"已导入 {len(new_df)} 个数据点")
        else:
            st.sidebar.error("文件无有效数值数据")
    except Exception as e:
        st.sidebar.error(f"读取失败：{e}")

# ----------------------------- 数据编辑器 -----------------------------
st.header("✏️ 手动输入数据")
edited_df = st.data_editor(
    st.session_state.data,
    num_rows="dynamic",
    use_container_width=True,
    column_config={
        "浓度 (mg/L)": st.column_config.NumberColumn("浓度 (mg/L)", min_value=0.0, step=0.1),
        "吸光度": st.column_config.NumberColumn("吸光度", min_value=0.0, step=0.01)
    }
)
# 清理数据类型
st.session_state.data = edited_df.dropna(how='all')
for col in st.session_state.data.columns:
    st.session_state.data[col] = pd.to_numeric(st.session_state.data[col], errors='coerce')
st.session_state.data = st.session_state.data.dropna()

# ----------------------------- 峰值/基线计算 -----------------------------
st.subheader("🔬 根据峰值/基线计算吸光度 (A = log₁₀(基线/峰值))")
with st.container():
    col1, col2, col3, col4 = st.columns([2,2,2,1])
    with col1:
        peak_conc = st.number_input("浓度 (mg/L)", value=0.0, step=0.1, key="peak_conc")
    with col2:
        peak_val = st.number_input("峰值", value=1.0, step=0.1, key="peak_val")
    with col3:
        base_val = st.number_input("基线", value=1.0, step=0.1, key="base_val")
    with col4:
        if st.button("➕ 添加数据点", use_container_width=True):
            if peak_val <= 0 or base_val <= 0:
                st.error("峰值和基线必须大于0")
            else:
                absorbance = math.log10(base_val / peak_val)
                new_row = pd.DataFrame({"浓度 (mg/L)": [peak_conc], "吸光度": [absorbance]})
                st.session_state.data = pd.concat([st.session_state.data, new_row], ignore_index=True)
                st.rerun()

# ----------------------------- 拟合按钮 -----------------------------
if st.button("📈 开始拟合", type="primary", use_container_width=True):
    if st.session_state.data.empty:
        st.error("没有有效数据，请先导入或手动输入数据")
    else:
        # 强制转换为 float64 数组
        conc = pd.to_numeric(st.session_state.data["浓度 (mg/L)"], errors='coerce').dropna().values
        abs_val = pd.to_numeric(st.session_state.data["吸光度"], errors='coerce').dropna().values
        if len(conc) == 0 or len(abs_val) == 0:
            st.error("数据包含无效数值，请检查")
        else:
            try:
                if fit_type_key == "quadratic":
                    if len(conc) < 3:
                        st.error("二次拟合至少需要3个数据点")
                    else:
                        a, b, c, r2 = quadratic_fit(conc, abs_val)
                        st.session_state.fit_params = {
                            "type": "quadratic",
                            "a": a, "b": b, "c": c,
                            "r2": r2,
                            "conc": conc, "abs": abs_val
                        }
                        st.success(f"拟合成功！R² = {r2:.6f}")
                else:
                    if len(conc) < 2:
                        st.error("线性拟合至少需要2个数据点")
                    else:
                        slope, intercept, r2 = linear_fit(conc, abs_val)
                        st.session_state.fit_params = {
                            "type": "linear",
                            "slope": slope, "intercept": intercept,
                            "r2": r2,
                            "conc": conc, "abs": abs_val
                        }
                        st.success(f"拟合成功！R² = {r2:.6f}")
            except Exception as e:
                st.error(f"拟合失败：{e}")

# ----------------------------- 显示结果 -----------------------------
if st.session_state.fit_params is not None:
    params = st.session_state.fit_params
    st.subheader("📐 拟合结果")
    if params["type"] == "quadratic":
        a, b, c = params["a"], params["b"], params["c"]
        st.latex(f"A = {a:.6e} \cdot C^2 + {b:.6f} \cdot C + {c:.6f}")
        st.metric("决定系数 R²", f"{params['r2']:.6f}")
    else:
        slope, intercept = params["slope"], params["intercept"]
        st.latex(f"A = {slope:.6f} \cdot C + {intercept:.6f}")
        st.metric("决定系数 R²", f"{params['r2']:.6f}")

    fig, ax = plt.subplots(figsize=(8, 5))
    ax.scatter(params["conc"], params["abs"], color='blue', label='数据点', s=60, zorder=3)
    conc_min, conc_max = params["conc"].min(), params["conc"].max()
    margin = (conc_max - conc_min)*0.05 if conc_max > conc_min else 0.1
    conc_plot = np.linspace(max(0, conc_min - margin), conc_max + margin, 200)
    if params["type"] == "quadratic":
        abs_plot = params["a"]*conc_plot**2 + params["b"]*conc_plot + params["c"]
    else:
        abs_plot = params["slope"]*conc_plot + params["intercept"]
    ax.plot(conc_plot, abs_plot, 'r-', label='拟合曲线', linewidth=2)
    ax.set_xlabel("浓度 (mg/L)")
    ax.set_ylabel("吸光度")
    ax.set_title("标准曲线")
    ax.grid(True, linestyle='--', alpha=0.6)
    ax.legend()
    st.pyplot(fig)

    buf = BytesIO()
    fig.savefig(buf, format="png", dpi=300, bbox_inches='tight')
    st.download_button(
        label="💾 下载曲线图 (PNG)",
        data=buf.getvalue(),
        file_name="standard_curve.png",
        mime="image/png"
    )

    st.subheader("🧮 计算")
    col_calc1, col_calc2 = st.columns(2)
    with col_calc1:
        st.write("**吸光度 → 浓度**")
        abs_input = st.number_input("吸光度值", value=0.0, step=0.01, key="calc_abs_input")
        if st.button("计算浓度", key="btn_conc"):
            if params["type"] == "quadratic":
                conc_out = conc_from_abs_quadratic(params["a"], params["b"], params["c"], abs_input)
            else:
                conc_out = conc_from_abs_linear(params["slope"], params["intercept"], abs_input)
            if conc_out is None:
                st.error("无有效浓度解")
            else:
                st.success(f"浓度 = {conc_out:.4f} mg/L")
    with col_calc2:
        st.write("**浓度 → 吸光度**")
        conc_input = st.number_input("浓度值 (mg/L)", value=0.0, step=0.1, key="calc_conc_input")
        if st.button("计算吸光度", key="btn_abs"):
            if params["type"] == "quadratic":
                abs_out = abs_from_conc_quadratic(params["a"], params["b"], params["c"], conc_input)
            else:
                abs_out = abs_from_conc_linear(params["slope"], params["intercept"], conc_input)
            st.success(f"吸光度 = {abs_out:.6f}")

else:
    st.info("请先导入数据或手动输入数据，然后点击「开始拟合」")

st.markdown("---")
st.caption("标准曲线计算器 | 支持线性/二次拟合 | 浓度与吸光度互算")