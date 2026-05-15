import tkinter as tk
from tkinter import filedialog, messagebox, ttk
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
from matplotlib.figure import Figure
import os

# 设置 matplotlib 中文字体
plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False

# ------------------------------
# 数据读取与拟合函数（保持不变）
# ------------------------------
def load_data_from_excel(file_path):
    try:
        df = pd.read_excel(file_path, header=0)
        cols = df.columns.tolist()
        conc = df[cols[0]].values.astype(float)
        abs_val = df[cols[1]].values.astype(float)
        return conc, abs_val
    except:
        try:
            df = pd.read_excel(file_path, header=None)
            conc = df.iloc[:, 0].values.astype(float)
            abs_val = df.iloc[:, 1].values.astype(float)
            return conc, abs_val
        except Exception as e:
            raise Exception(f"读取失败：{e}")

def quadratic_fit(conc, abs_val):
    if len(conc) < 3:
        raise Exception("二次拟合至少需要3个数据点")
    a, b, c = np.polyfit(conc, abs_val, 2)
    pred = a * conc**2 + b * conc + c
    ss_res = np.sum((abs_val - pred)**2)
    ss_tot = np.sum((abs_val - np.mean(abs_val))**2)
    r2 = 1 - ss_res / ss_tot
    return a, b, c, r2

def linear_fit(conc, abs_val):
    if len(conc) < 2:
        raise Exception("线性拟合至少需要2个数据点")
    slope, intercept = np.polyfit(conc, abs_val, 1)
    pred = slope * conc + intercept
    ss_res = np.sum((abs_val - pred)**2)
    ss_tot = np.sum((abs_val - np.mean(abs_val))**2)
    r2 = 1 - ss_res / ss_tot
    return slope, intercept, r2

def concentration_from_absorbance_quadratic(a, b, c, absorbance):
    A, B, C = a, b, c - absorbance
    delta = B*B - 4*A*C
    if delta < 0:
        return None
    sqrt_delta = np.sqrt(delta)
    c1 = (-B + sqrt_delta) / (2*A)
    c2 = (-B - sqrt_delta) / (2*A)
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
    return a * concentration**2 + b * concentration + c

def absorbance_from_concentration_linear(slope, intercept, concentration):
    return slope * concentration + intercept

# ------------------------------
# GUI 主程序（增强版）
# ------------------------------
class CurveApp:
    def __init__(self, root):
        self.root = root
        self.root.title("标准曲线计算器 - 增强版")
        self.root.geometry("1250x850")
        self.root.resizable(True, True)
        # 设置程序图标（可选，使用默认）
        try:
            self.root.iconbitmap(default='icon.ico')  # 如果有图标文件
        except:
            pass

        # 存储拟合参数
        self.fit_type = "quadratic"
        self.a = self.b = self.c = None
        self.slope = self.intercept = None
        self.r2 = None
        self.conc_data = None
        self.abs_data = None
        self.fit_conc_plot = None
        self.fit_abs_plot = None

        # 手动输入数据行的引用列表
        self.manual_rows = []

        # 是否显示数据标签
        self.show_labels = tk.BooleanVar(value=True)

        self.create_widgets()

    def create_widgets(self):
        # 使用 ttk 样式
        style = ttk.Style()
        style.theme_use('clam')
        style.configure('TLabel', font=('微软雅黑', 9))
        style.configure('TButton', font=('微软雅黑', 9))
        style.configure('TRadiobutton', font=('微软雅黑', 9))

        # 左侧控制面板
        left_frame = tk.Frame(self.root, width=380, bg='#f5f5f5', relief=tk.RAISED, bd=2)
        left_frame.pack(side=tk.LEFT, fill=tk.Y, padx=5, pady=5)
        left_frame.pack_propagate(False)

        # 右侧绘图区域
        right_frame = tk.Frame(self.root, bg='white', relief=tk.SUNKEN, bd=2)
        right_frame.pack(side=tk.RIGHT, fill=tk.BOTH, expand=True, padx=5, pady=5)

        # ---------- 左侧公共控件 ----------
        # 拟合类型选择
        fit_type_frame = tk.LabelFrame(left_frame, text="拟合类型", font=('微软雅黑', 10, 'bold'),
                                       bg='#f5f5f5', fg='#333', padx=5, pady=5)
        fit_type_frame.pack(fill=tk.X, padx=8, pady=5)
        self.fit_var = tk.StringVar(value="quadratic")
        tk.Radiobutton(fit_type_frame, text="二次拟合 (y = ax² + bx + c)", variable=self.fit_var,
                       value="quadratic", bg='#f5f5f5', font=('微软雅黑', 9)).pack(anchor=tk.W)
        tk.Radiobutton(fit_type_frame, text="线性拟合 (y = kx + b)", variable=self.fit_var,
                       value="linear", bg='#f5f5f5', font=('微软雅黑', 9)).pack(anchor=tk.W)

        # 醒目的“开始拟合”按钮
        fit_btn_frame = tk.Frame(left_frame, bg='#f5f5f5')
        fit_btn_frame.pack(fill=tk.X, padx=8, pady=5)
        self.fit_button = tk.Button(fit_btn_frame, text="📈 开始拟合 (根据当前数据源)",
                                    command=self.fit_from_current_source,
                                    bg='#4CAF50', fg='white', font=('微软雅黑', 10, 'bold'),
                                    relief=tk.RAISED, bd=2, padx=5, pady=2)
        self.fit_button.pack(fill=tk.X, pady=5)

        # 拟合结果显示
        result_frame = tk.LabelFrame(left_frame, text="拟合结果", font=('微软雅黑', 10, 'bold'),
                                     bg='#f5f5f5', fg='#333', padx=5, pady=5)
        result_frame.pack(fill=tk.X, padx=8, pady=5)
        self.equation_label = tk.Label(result_frame, text="未拟合", fg="#2c3e50", bg='#f5f5f5',
                                       justify=tk.LEFT, font=('微软雅黑', 9))
        self.equation_label.pack(anchor=tk.W)
        self.r2_label = tk.Label(result_frame, text="", fg="#27ae60", bg='#f5f5f5',
                                 font=('微软雅黑', 9))
        self.r2_label.pack(anchor=tk.W)

        # 计算区域
        calc_frame = tk.LabelFrame(left_frame, text="计算", font=('微软雅黑', 10, 'bold'),
                                   bg='#f5f5f5', fg='#333', padx=5, pady=5)
        calc_frame.pack(fill=tk.X, padx=8, pady=5)

        # 吸光度 -> 浓度
        tk.Label(calc_frame, text="吸光度:", bg='#f5f5f5', font=('微软雅黑', 9)).grid(row=0, column=0, sticky=tk.E, pady=3)
        self.abs_entry = tk.Entry(calc_frame, width=12, font=('微软雅黑', 9))
        self.abs_entry.grid(row=0, column=1, padx=5)
        tk.Button(calc_frame, text="→ 计算浓度", command=self.calc_conc,
                  bg='#3498db', fg='white', font=('微软雅黑', 9), relief=tk.RAISED).grid(row=0, column=2, padx=5)
        self.conc_label = tk.Label(calc_frame, text="--- mg/L", fg="#e74c3c", bg='#f5f5f5',
                                   width=12, anchor=tk.W, font=('微软雅黑', 9))
        self.conc_label.grid(row=0, column=3, padx=5)

        # 浓度 -> 吸光度
        tk.Label(calc_frame, text="浓度(mg/L):", bg='#f5f5f5', font=('微软雅黑', 9)).grid(row=1, column=0, sticky=tk.E, pady=3)
        self.conc_entry = tk.Entry(calc_frame, width=12, font=('微软雅黑', 9))
        self.conc_entry.grid(row=1, column=1, padx=5)
        tk.Button(calc_frame, text="→ 计算吸光度", command=self.calc_abs,
                  bg='#3498db', fg='white', font=('微软雅黑', 9), relief=tk.RAISED).grid(row=1, column=2, padx=5)
        self.abs_label = tk.Label(calc_frame, text="---", fg="#e74c3c", bg='#f5f5f5',
                                  width=12, anchor=tk.W, font=('微软雅黑', 9))
        self.abs_label.grid(row=1, column=3, padx=5)

        # 绘图选项
        plot_opt_frame = tk.LabelFrame(left_frame, text="绘图选项", font=('微软雅黑', 10, 'bold'),
                                       bg='#f5f5f5', fg='#333', padx=5, pady=5)
        plot_opt_frame.pack(fill=tk.X, padx=8, pady=5)
        tk.Checkbutton(plot_opt_frame, text="显示数据点标签", variable=self.show_labels,
                       command=self.toggle_labels, bg='#f5f5f5', font=('微软雅黑', 9)).pack(anchor=tk.W)

        help_text = "说明：\n• 选择拟合类型后，在下方标签页准备数据\n• 点击绿色「开始拟合」按钮\n• 手动输入至少2对数据（线性）或3对（二次）"
        help_label = tk.Label(left_frame, text=help_text, justify=tk.LEFT, bg='#e9ecef',
                              relief=tk.GROOVE, font=('微软雅黑', 8), padx=5, pady=5)
        help_label.pack(fill=tk.X, padx=8, pady=10)

        # ----------------- 数据源 Notebook -----------------
        self.notebook = ttk.Notebook(left_frame)
        self.notebook.pack(fill=tk.BOTH, expand=True, padx=8, pady=5)

        # 标签页1：Excel文件
        excel_frame = ttk.Frame(self.notebook)
        self.notebook.add(excel_frame, text="📁 Excel文件")

        file_frame = tk.Frame(excel_frame, bg='#fafafa')
        file_frame.pack(fill=tk.X, padx=5, pady=5)
        self.file_path_var = tk.StringVar()
        tk.Entry(file_frame, textvariable=self.file_path_var, width=28, font=('微软雅黑', 9)).pack(side=tk.LEFT, padx=2)
        tk.Button(file_frame, text="浏览", command=self.select_file,
                  bg='#95a5a6', fg='white', font=('微软雅黑', 9)).pack(side=tk.LEFT, padx=2)
        tk.Label(excel_frame, text="选择文件后，点击上方「开始拟合」按钮", fg="#7f8c8d",
                 bg='#fafafa', font=('微软雅黑', 8)).pack(pady=5)

        # 标签页2：手动输入
        manual_frame = ttk.Frame(self.notebook)
        self.notebook.add(manual_frame, text="✍️ 手动输入")

        # 手动输入区域的滚动框架
        canvas = tk.Canvas(manual_frame, borderwidth=0, bg='#fafafa')
        scrollbar = ttk.Scrollbar(manual_frame, orient="vertical", command=canvas.yview)
        self.manual_inner = tk.Frame(canvas, bg='#fafafa')
        self.manual_inner.bind("<Configure>", lambda e: canvas.configure(scrollregion=canvas.bbox("all")))
        canvas.create_window((0, 0), window=self.manual_inner, anchor="nw")
        canvas.configure(yscrollcommand=scrollbar.set)

        canvas.pack(side="left", fill="both", expand=True)
        scrollbar.pack(side="right", fill="y")

        # 手动输入控制按钮
        btn_frame = tk.Frame(manual_frame, bg='#fafafa')
        btn_frame.pack(fill=tk.X, pady=5)
        tk.Button(btn_frame, text="➕ 添加数据行", command=self.add_manual_row,
                  bg='#2ecc71', fg='white', font=('微软雅黑', 9)).pack(side=tk.LEFT, padx=5)
        tk.Button(btn_frame, text="🗑️ 清空所有行", command=self.clear_manual_rows,
                  bg='#e74c3c', fg='white', font=('微软雅黑', 9)).pack(side=tk.LEFT, padx=5)

        # 添加初始3行空数据
        for _ in range(3):
            self.add_manual_row()

        # ----------------- 右侧绘图区域 -----------------
        self.fig = Figure(figsize=(7.5, 5.5), dpi=100, facecolor='white')
        self.ax = self.fig.add_subplot(111)
        self.ax.set_xlabel("浓度 (mg/L)", fontsize=10)
        self.ax.set_ylabel("吸光度", fontsize=10)
        self.ax.set_title("标准曲线", fontsize=12, fontweight='bold')
        self.ax.grid(True, linestyle='--', alpha=0.6)

        self.canvas = FigureCanvasTkAgg(self.fig, master=right_frame)
        self.canvas.draw()
        self.canvas.get_tk_widget().pack(fill=tk.BOTH, expand=True)

        # 状态栏
        self.status_var = tk.StringVar()
        self.status_var.set("就绪")
        status_bar = tk.Label(self.root, textvariable=self.status_var, bd=1,
                              relief=tk.SUNKEN, anchor=tk.W, bg='#ecf0f1', font=('微软雅黑', 8))
        status_bar.pack(side=tk.BOTTOM, fill=tk.X)

    # ----------------- 数据源判断与统一拟合入口 -----------------
    def fit_from_current_source(self):
        current_tab = self.notebook.select()
        tab_text = self.notebook.tab(current_tab, "text")
        if tab_text == "📁 Excel文件":
            self.fit_from_excel()
        else:
            self.fit_from_manual()

    def select_file(self):
        file_path = filedialog.askopenfilename(
            title="选择 Excel 文件",
            filetypes=[("Excel files", "*.xlsx *.xls"), ("All files", "*.*")]
        )
        if file_path:
            self.file_path_var.set(file_path)

    def fit_from_excel(self):
        file_path = self.file_path_var.get().strip()
        if not os.path.isfile(file_path):
            messagebox.showerror("错误", "文件不存在，请先选择文件")
            return
        try:
            conc, abs_val = load_data_from_excel(file_path)
            self.perform_fit(conc, abs_val, "Excel文件")
        except Exception as e:
            messagebox.showerror("拟合失败", str(e))
            self.status_var.set("拟合失败")

    def fit_from_manual(self):
        conc, abs_val = self.get_manual_data()
        if len(conc) == 0:
            messagebox.showerror("错误", "没有有效数据，请填写浓度和吸光度")
            return
        self.perform_fit(conc, abs_val, "手动输入")

    # ----------------- 手动输入行管理 -----------------
    def add_manual_row(self, conc_val="", abs_val=""):
        row_frame = tk.Frame(self.manual_inner, bd=1, relief=tk.GROOVE, bg='#fafafa')
        row_frame.pack(fill=tk.X, pady=2)

        conc_entry = tk.Entry(row_frame, width=12, font=('微软雅黑', 9))
        conc_entry.pack(side=tk.LEFT, padx=5)
        conc_entry.insert(0, conc_val)

        abs_entry = tk.Entry(row_frame, width=12, font=('微软雅黑', 9))
        abs_entry.pack(side=tk.LEFT, padx=5)
        abs_entry.insert(0, abs_val)

        del_btn = tk.Button(row_frame, text="删除", command=lambda: self.delete_manual_row(row_frame),
                            fg='white', bg='#e67e22', font=('微软雅黑', 8))
        del_btn.pack(side=tk.LEFT, padx=5)

        self.manual_rows.append((conc_entry, abs_entry, row_frame))

    def delete_manual_row(self, row_frame):
        for i, (_, _, frame) in enumerate(self.manual_rows):
            if frame == row_frame:
                frame.destroy()
                self.manual_rows.pop(i)
                break

    def clear_manual_rows(self):
        for conc_entry, abs_entry, frame in self.manual_rows:
            frame.destroy()
        self.manual_rows.clear()
        # 添加两行空行以便继续输入
        for _ in range(2):
            self.add_manual_row()

    def get_manual_data(self):
        conc_list = []
        abs_list = []
        for conc_entry, abs_entry, _ in self.manual_rows:
            conc_str = conc_entry.get().strip()
            abs_str = abs_entry.get().strip()
            if conc_str == "" or abs_str == "":
                continue
            try:
                c = float(conc_str)
                a = float(abs_str)
                conc_list.append(c)
                abs_list.append(a)
            except ValueError:
                continue
        return np.array(conc_list), np.array(abs_list)

    # ----------------- 公共拟合与绘图 -----------------
    def perform_fit(self, conc, abs_val, data_source):
        self.fit_type = self.fit_var.get()
        if self.fit_type == "quadratic" and len(conc) < 3:
            messagebox.showerror("数据不足", "二次拟合至少需要3个数据点")
            return
        if self.fit_type == "linear" and len(conc) < 2:
            messagebox.showerror("数据不足", "线性拟合至少需要2个数据点")
            return

        self.conc_data = conc
        self.abs_data = abs_val

        if self.fit_type == "quadratic":
            a, b, c, r2 = quadratic_fit(conc, abs_val)
            self.a, self.b, self.c = a, b, c
            self.slope = self.intercept = None
            eq_text = f"吸光度 = {a:.6e}·C² + {b:.6f}·C + {c:.6f}"
            conc_min, conc_max = conc.min(), conc.max()
            margin = (conc_max - conc_min) * 0.05 if conc_max > conc_min else 0.1
            conc_plot = np.linspace(max(0, conc_min - margin), conc_max + margin, 200)
            abs_plot = a * conc_plot**2 + b * conc_plot + c
            title = f"标准曲线 (二次拟合) - {data_source}"
        else:
            slope, intercept, r2 = linear_fit(conc, abs_val)
            self.slope, self.intercept = slope, intercept
            self.a = self.b = self.c = None
            eq_text = f"吸光度 = {slope:.6f}·C + {intercept:.6f}"
            conc_min, conc_max = conc.min(), conc.max()
            margin = (conc_max - conc_min) * 0.05 if conc_max > conc_min else 0.1
            conc_plot = np.linspace(max(0, conc_min - margin), conc_max + margin, 200)
            abs_plot = slope * conc_plot + intercept
            title = f"标准曲线 (线性拟合) - {data_source}"

        self.r2 = r2
        self.fit_conc_plot = conc_plot
        self.fit_abs_plot = abs_plot

        self.equation_label.config(text=eq_text)
        self.r2_label.config(text=f"R² = {r2:.6f}")
        self.update_plot(title)
        self.status_var.set(f"拟合成功，使用 {len(conc)} 个数据点 ({data_source})")

    def update_plot(self, title=None):
        if self.conc_data is None:
            return
        self.ax.clear()
        # 散点图
        scatter = self.ax.scatter(self.conc_data, self.abs_data, color='#1f77b4',
                                  label='数据点', s=60, zorder=3, edgecolors='black', linewidth=0.5)

        # 添加数据标签（如果勾选）
        if self.show_labels.get():
            for i, (x, y) in enumerate(zip(self.conc_data, self.abs_data)):
                label = f"({x:.2f}, {y:.3f})"
                self.ax.annotate(label, (x, y), textcoords="offset points", xytext=(5, 5),
                                 fontsize=8, alpha=0.7, bbox=dict(boxstyle='round,pad=0.2', fc='yellow', alpha=0.5))

        # 拟合曲线
        if self.fit_conc_plot is not None:
            self.ax.plot(self.fit_conc_plot, self.fit_abs_plot, 'r-',
                         label='拟合曲线', linewidth=2, zorder=2)

        self.ax.set_xlabel("浓度 (mg/L)", fontsize=10)
        self.ax.set_ylabel("吸光度", fontsize=10)
        self.ax.set_title(title if title else "标准曲线", fontsize=12, fontweight='bold')
        self.ax.grid(True, linestyle='--', alpha=0.6)
        self.ax.legend(loc='best', fontsize=9)

        # 如果有标记的计算点
        if hasattr(self, 'mark_x') and hasattr(self, 'mark_y'):
            self.ax.scatter(self.mark_x, self.mark_y, color='orange', s=120, marker='*',
                            edgecolors='black', label='当前计算点', zorder=5)
            self.ax.legend(loc='best', fontsize=9)

        self.canvas.draw()

    def toggle_labels(self):
        """刷新绘图以显示或隐藏标签"""
        if self.conc_data is not None:
            self.update_plot()

    def clear_mark(self):
        if hasattr(self, 'mark_x'):
            delattr(self, 'mark_x')
            delattr(self, 'mark_y')
        self.update_plot()

    def calc_conc(self):
        if self.fit_type == "quadratic" and self.a is None:
            messagebox.showwarning("未拟合", "请先拟合曲线")
            return
        if self.fit_type == "linear" and self.slope is None:
            messagebox.showwarning("未拟合", "请先拟合曲线")
            return
        try:
            abs_val = float(self.abs_entry.get())
            if self.fit_type == "quadratic":
                conc = concentration_from_absorbance_quadratic(self.a, self.b, self.c, abs_val)
            else:
                conc = concentration_from_absorbance_linear(self.slope, self.intercept, abs_val)
            if conc is None:
                self.conc_label.config(text="无解")
                self.status_var.set("无有效浓度解")
                self.clear_mark()
            else:
                self.conc_label.config(text=f"{conc:.4f} mg/L")
                self.status_var.set(f"浓度 = {conc:.4f} mg/L")
                self.mark_x = conc
                self.mark_y = abs_val
                self.update_plot()
        except ValueError:
            messagebox.showerror("输入错误", "请输入有效的数字")

    def calc_abs(self):
        if self.fit_type == "quadratic" and self.a is None:
            messagebox.showwarning("未拟合", "请先拟合曲线")
            return
        if self.fit_type == "linear" and self.slope is None:
            messagebox.showwarning("未拟合", "请先拟合曲线")
            return
        try:
            conc = float(self.conc_entry.get())
            if self.fit_type == "quadratic":
                abs_val = absorbance_from_concentration_quadratic(self.a, self.b, self.c, conc)
            else:
                abs_val = absorbance_from_concentration_linear(self.slope, self.intercept, conc)
            self.abs_label.config(text=f"{abs_val:.6f}")
            self.status_var.set(f"吸光度 = {abs_val:.6f}")
            self.mark_x = conc
            self.mark_y = abs_val
            self.update_plot()
        except ValueError:
            messagebox.showerror("输入错误", "请输入有效的数字")

if __name__ == "__main__":
    root = tk.Tk()
    app = CurveApp(root)
    root.mainloop()