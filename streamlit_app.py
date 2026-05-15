import streamlit as st
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

# 设置中文字体
plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False


# ------------------------------
# 核心计算函数
# ------------------------------
def quadratic_fit(conc, abs_val):
    if len(conc) < 3:
        raise Exception("二次拟合至少需要3个数据点")
    a, b, c = np.polyfit(conc, abs_val, 2)
    pred = a * conc ** 2 + b * conc + c
    ss_res = np.sum((abs_val - pred) ** 2)
    ss_tot = np.sum((abs_val - np.mean(abs_val)) ** 2)
    r2 = 1 - ss_res / ss_tot
    return a, b, c, r2


def linear_fit(conc, abs_val):
    if len(conc) < 2:
        raise Exception("线性拟合至少需要2个数据点")
    slope, intercept = np.polyfit(conc, abs_val, 1)
    pred = slope * conc + intercept
    ss_res = np.sum((abs_val - pred) ** 2)
    ss_tot = np.sum((abs_val - np.mean(abs_val)) ** 2)
    r2 = 1 - ss_res / ss_tot
    return slope, intercept, r2


def concentration_from_absorbance_quadratic(a, b, c, absorbance):
    A, B, C = a, b, c - absorbance
    delta = B * B - 4 * A * C
    if delta < 0:
        return None
    sqrt_delta = np.sqrt(delta)
    c1 = (-B + sqrt_delta) / (2 * A)
    c2 = (-B - sqrt_delta) / (2 * A)
    valid = [c for c in (c1, c2) if c >= 0]
    if not valid:
        return None
    return min(valid)


def concentration_from_absorbance_linear(slope, intercept, absorbance):
    if slope == 0:
        return None
    conc = (absorbance - intercept) / slope
    return conc if conc >= 0 else None


def absorbance_from_concentration_quadratic(a, b, c, concentration):
    return a * concentration ** 2 + b * concentration + c


def absorbance_from_concentration_linear(slope, intercept, concentration):
    return slope * concentration + intercept


# ------------------------------
# Streamlit 界面
# ------------------------------
st.set_page_config(page_title="标准曲线计算器", layout="wide")
st.title("📈 标准曲线计算器 (手机/电脑通用)")

fit_type = st.sidebar.radio("拟合类型", ("二次拟合 (y = ax² + bx + c)", "线性拟合 (y = kx + b)"))
is_quadratic = (fit_type == "二次拟合 (y = ax² + bx + c)")

data_source = st.sidebar.radio("数据来源", ("📁 上传 Excel 文件", "✍️ 手动输入数据"))

conc_data = None
abs_data = None

if data_source == "📁 上传 Excel 文件":
    uploaded_file = st.file_uploader("选择 Excel 文件 (前两列为浓度、吸光度)", type=["xlsx", "xls"])
    if uploaded_file is not None:
        try:
            df = pd.read_excel(uploaded_file, header=0)
            cols = df.columns.tolist()
            conc_data = df[cols[0]].values.astype(float)
            abs_data = df[cols[1]].values.astype(float)
        except:
            df = pd.read_excel(uploaded_file, header=None)
            conc_data = df.iloc[:, 0].values.astype(float)
            abs_data = df.iloc[:, 1].values.astype(float)
        st.success(f"成功读取 {len(conc_data)} 个数据点")

else:
    st.subheader("手动输入浓度与吸光度")
    if "manual_rows" not in st.session_state:
        st.session_state.manual_rows = [{"conc": "", "abs": ""} for _ in range(3)]

    # 显示可增删的表格
    col1, col2, col3 = st.columns([2, 2, 1])
    col1.write("**浓度 (mg/L)**")
    col2.write("**吸光度**")
    col3.write("**操作**")

    rows_to_remove = []
    for idx, row in enumerate(st.session_state.manual_rows):
        cols = st.columns([2, 2, 1])
        conc_val = cols[0].text_input(f"浓度{idx + 1}", value=row["conc"], key=f"conc_{idx}",
                                      label_visibility="collapsed")
        abs_val = cols[1].text_input(f"吸光度{idx + 1}", value=row["abs"], key=f"abs_{idx}",
                                     label_visibility="collapsed")
        if cols[2].button("删除", key=f"del_{idx}"):
            rows_to_remove.append(idx)
        st.session_state.manual_rows[idx]["conc"] = conc_val
        st.session_state.manual_rows[idx]["abs"] = abs_val

    for idx in reversed(rows_to_remove):
        st.session_state.manual_rows.pop(idx)

    if st.button("➕ 添加一行"):
        st.session_state.manual_rows.append({"conc": "", "abs": ""})
        st.rerun()

    conc_list, abs_list = [], []
    for row in st.session_state.manual_rows:
        if row["conc"].strip() and row["abs"].strip():
            try:
                conc_list.append(float(row["conc"]))
                abs_list.append(float(row["abs"]))
            except:
                pass
    if conc_list:
        conc_data = np.array(conc_list)
        abs_data = np.array(abs_list)
        st.info(f"已收集 {len(conc_data)} 个有效数据点")

if conc_data is not None and len(conc_data) > 0:
    if is_quadratic and len(conc_data) < 3:
        st.error("二次拟合至少需要3个数据点，请补充数据")
    elif not is_quadratic and len(conc_data) < 2:
        st.error("线性拟合至少需要2个数据点，请补充数据")
    else:
        if is_quadratic:
            a, b, c, r2 = quadratic_fit(conc_data, abs_data)
            eq_text = f"吸光度 = {a:.6e}·C² + {b:.6f}·C + {c:.6f}"
        else:
            slope, intercept, r2 = linear_fit(conc_data, abs_data)
            eq_text = f"吸光度 = {slope:.6f}·C + {intercept:.6f}"

        st.success("拟合成功")
        st.latex(eq_text)
        st.metric("决定系数 R²", f"{r2:.6f}")

        # 绘图
        fig, ax = plt.subplots(figsize=(6, 4))
        ax.scatter(conc_data, abs_data, color='blue', label='数据点', s=60)
        conc_min, conc_max = conc_data.min(), conc_data.max()
        margin = (conc_max - conc_min) * 0.05 if conc_max > conc_min else 0.1
        plot_conc = np.linspace(max(0, conc_min - margin), conc_max + margin, 200)
        if is_quadratic:
            plot_abs = a * plot_conc ** 2 + b * plot_conc + c
        else:
            plot_abs = slope * plot_conc + intercept
        ax.plot(plot_conc, plot_abs, 'r-', label='拟合曲线', linewidth=2)
        ax.set_xlabel("浓度 (mg/L)")
        ax.set_ylabel("吸光度")
        ax.set_title("标准曲线")
        ax.grid(True, linestyle='--', alpha=0.6)
        ax.legend()
        st.pyplot(fig)

        # 计算模块
        st.subheader("🔢 计算")
        calc_type = st.radio("计算方向", ("吸光度 → 浓度", "浓度 → 吸光度"))

        if calc_type == "吸光度 → 浓度":
            abs_input = st.number_input("请输入吸光度值", value=0.0, step=0.01, format="%.6f")
            if st.button("计算浓度"):
                if is_quadratic:
                    conc = concentration_from_absorbance_quadratic(a, b, c, abs_input)
                else:
                    conc = concentration_from_absorbance_linear(slope, intercept, abs_input)
                if conc is None:
                    st.error("无有效浓度解（可能超出范围）")
                else:
                    st.success(f"浓度 = **{conc:.4f} mg/L**")
        else:
            conc_input = st.number_input("请输入浓度 (mg/L)", value=0.0, step=1.0, format="%.2f")
            if st.button("计算吸光度"):
                if is_quadratic:
                    abs_val = absorbance_from_concentration_quadratic(a, b, c, conc_input)
                else:
                    abs_val = absorbance_from_concentration_linear(slope, intercept, conc_input)
                st.success(f"吸光度 = **{abs_val:.6f}**")
else:
    st.info("请通过左侧面板上传 Excel 文件或手动输入数据，然后等待自动拟合。")